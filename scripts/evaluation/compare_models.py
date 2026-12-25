"""Compares detectors (Ultralytics .pt or YOLOX .pth) with one evaluator on the same images.

Why one evaluator: Ultralytics `val` and YOLOX's pycocotools evaluation compute AP slightly
differently, so their numbers cannot be compared directly. Here every model goes through the
same tiling, NMS, matching and AP code (defined below).

Two image sets:
  val   validation tiles of the dataset (550 tiles of 640x640; group = clean / haze)
  test  full-resolution held-out frames (test-seti: 50 images, synthetic fog levels)

Usage (one call per model; YOLOX needs the edgeai-yolox environment on PYTHONPATH):
  python compare_models.py run --name yolo26n --kind ultra --weights best.pt --set val  --data <yeni_dataset> --out <dir>
  python compare_models.py run --name yolo26n --kind ultra --weights best.pt --set test --data <test-seti>   --out <dir>
  python compare_models.py run --name yolox --kind yolox --weights best_ckpt.pth --set test --data <test-seti> --out <dir>
  python compare_models.py latency --name yolo26n --kind ultra --weights best.pt --data <test-seti> --out <dir> --device 0
  python compare_models.py report --dir <dir> --out <report.md>
  python compare_models.py select --dir <dir> --out <selection.md>   (composite score + paired bootstrap)
  python compare_models.py threshold --dir <dir> --name yolo26n --out <thresholds.md>   (confidence threshold sweep)

`run` writes <dir>/<set>_<name>.json (per-image scores and match flags); `report` merges them into
Markdown tables with bootstrap 95% confidence intervals (images are resampled).
"""
import argparse
import csv
import glob
import json
import os
import sys
import time

import cv2
import numpy as np
import torch
from torchvision.ops import nms as tv_nms

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

NMS_IOU = 0.3     # final NMS across tiles (project setting)
CONF_OP = 0.25    # operating point for recall / precision / F1 (project setting)
CONF_MIN = 0.001  # low threshold so that AP sees the whole precision-recall curve

TILE, STRIDE = 640, 512


# ---------------------------------------------------------------- tiling, NMS, matching, AP
def tile_starts(total, stride=STRIDE):
    last = max(total - TILE, 0)
    xs = list(range(0, last + 1, stride))
    if xs[-1] != last:
        xs.append(last)
    return xs


def nms_keep(b, s, iou):
    if len(b) == 0:
        return b, s
    k = tv_nms(torch.tensor(b), torch.tensor(s), iou).numpy()
    return b[k], s[k]


def _iou(a, b):
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), np.float32)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]); bb = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (aa[:, None] + bb[None, :] - inter + 1e-9)


def match_frame(pred, score, gt, thr=0.5):
    """Greedy one-to-one matching by score (IoU >= thr). Returns a true-positive flag per prediction."""
    tp = np.zeros(len(pred), np.float32)
    if len(gt) and len(pred):
        M = _iou(pred, gt)
        matched = np.zeros(len(gt), bool)
        for i in np.argsort(-score):
            cand = np.where(~matched)[0]
            if len(cand) == 0:
                break
            j = cand[np.argmax(M[i][cand])]
            if M[i][j] >= thr:
                matched[j] = True
                tp[i] = 1
    return tp


def average_precision(scores, tp, n_gt):
    """All-point interpolated AP (VOC 2010+)."""
    order = np.argsort(-scores)
    tp = tp[order]
    tpc = np.cumsum(tp); fpc = np.cumsum(1 - tp)
    rec = tpc / max(n_gt, 1)
    prec = tpc / np.maximum(tpc + fpc, 1e-9)
    mrec = np.concatenate([[0.0], rec, [1.0]]); mpre = np.concatenate([[0.0], prec, [0.0]])
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


# ---------------------------------------------------------------- detectors
class UltraDetector:
    """Ultralytics model: list of BGR tiles -> list of (boxes xyxy, scores)."""

    def __init__(self, weights, device=None):
        from ultralytics import YOLO
        self.model, self.device = YOLO(weights), device

    def __call__(self, tiles):
        out = []
        for r in self.model.predict(tiles, imgsz=TILE, conf=CONF_MIN, device=self.device, verbose=False):
            out.append((r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()))
        return out


class YoloxDetector:
    """YOLOX-s-lite checkpoint. Input: raw BGR 0-255 (no normalisation), grey (114) padding."""

    def __init__(self, weights, device=None):
        import torch
        os.environ.setdefault("YOLOX_VERI", ".")
        os.environ.setdefault("YOLOX_CIKTI", ".")
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "training"))
        from yolox_exp import Exp
        self.torch = torch
        self.dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = Exp().get_model()
        self.model.load_state_dict(torch.load(weights, map_location="cpu")["model"])
        self.model.to(self.dev).eval()

    def __call__(self, tiles):
        from yolox.utils import postprocess
        torch = self.torch
        batch = np.full((len(tiles), 3, TILE, TILE), 114, np.float32)
        for i, t in enumerate(tiles):
            batch[i, :, :t.shape[0], :t.shape[1]] = t.transpose(2, 0, 1)
        with torch.no_grad():
            pred = self.model(torch.from_numpy(batch).to(self.dev))
            dets = postprocess(pred, 1, conf_thre=CONF_MIN, nms_thre=0.65)
        out = []
        for d in dets:
            if d is None:
                out.append((np.zeros((0, 4), np.float32), np.zeros(0, np.float32)))
            else:
                d = d.cpu().numpy()
                out.append((d[:, :4], d[:, 4] * d[:, 5]))
        return out


def detect_frame(detector, img, bs=16):
    """Tiles the frame (640 px, stride 512), detects on every tile, maps boxes to frame coordinates."""
    H, W = img.shape[:2]
    tiles, offs = [], []
    for y in tile_starts(H):
        for x in tile_starts(W):
            tiles.append(img[y:y + TILE, x:x + TILE])
            offs.append((x, y))
    boxes, scores = [], []
    for i in range(0, len(tiles), bs):
        for (x, y), (b, s) in zip(offs[i:i + bs], detector(tiles[i:i + bs])):
            if len(b):
                boxes.append(b + np.array([x, y, x, y], np.float32))
                scores.append(s)
    if not boxes:
        return np.zeros((0, 4), np.float32), np.zeros(0, np.float32)
    return np.concatenate(boxes), np.concatenate(scores)


# ---------------------------------------------------------------- image sets
def read_image(path):
    return cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)


def read_labels(path, W, H):
    boxes = []
    if os.path.exists(path):
        for line in open(path, encoding="utf-8").read().splitlines():
            if line.strip():
                _, cx, cy, w, h = map(float, line.split()[:5])
                boxes.append([(cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H])
    return np.array(boxes, np.float32).reshape(-1, 4)


# foggy-test-dataset uses English names; groups and frame order stay those of test-seti
EN_GROUPS = {"clear": "temiz", "light": "hafif", "medium": "orta", "dense": "yogun", "empty": "insansiz"}


def load_set(kind, data):
    """Returns [(group list, image path, label path)]. A frame may belong to several groups."""
    items = []
    if kind == "val":
        with open(os.path.join(data, "manifest.csv"), encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r["bolme"] != "val":
                    continue
                groups = ["tumu", "kaynak_" + r["kaynak"],
                          "temiz" if r["kosul"] == "temiz" else "sisli"]
                items.append((groups, os.path.join(data, "images", "val", r["dosya"] + ".jpg"),
                              os.path.join(data, "labels", "val", r["dosya"] + ".txt")))
    else:
        images, labels = (("images", "labels") if os.path.isdir(os.path.join(data, "images"))
                          else ("goruntuler", "etiketler"))
        frames = []
        for p in glob.glob(os.path.join(data, images, "*.jpg")):
            name = os.path.splitext(os.path.basename(p))[0]
            group, no = name.rsplit("-", 1)
            group = EN_GROUPS.get(group, group)
            frames.append((group + "-" + no, group, p, os.path.join(data, labels, name + ".txt")))
        items = [(["tumu", group], p, lab) for _, group, p, lab in sorted(frames)]
    return items


# ---------------------------------------------------------------- run / report
def cmd_run(a):
    detector = (UltraDetector if a.kind == "ultra" else YoloxDetector)(a.weights, a.device)
    items = load_set(a.set, a.data)
    if a.limit:
        items = items[:a.limit]
    frames, t0 = [], time.time()
    for groups, img_path, lab_path in items:
        img = read_image(img_path)
        gt = read_labels(lab_path, img.shape[1], img.shape[0])
        b, s = nms_keep(*detect_frame(detector, img), NMS_IOU)
        frames.append(dict(groups=groups, n_gt=len(gt), scores=s.tolist(),
                           tp=match_frame(b, s, gt).tolist()))
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, "%s_%s.json" % (a.set, a.name))
    json.dump(dict(name=a.name, set=a.set, seconds=round(time.time() - t0, 1), frames=frames),
              open(path, "w"))
    print("written", path, "(%d frames, %.0f s)" % (len(frames), time.time() - t0))


def metrics(frames):
    """mAP50, recall / precision / F1 at CONF_OP, best F1 over all thresholds, false alarms per frame."""
    if not frames:
        return None
    s = np.concatenate([np.array(f["scores"], np.float32) for f in frames])
    tp = np.concatenate([np.array(f["tp"], np.float32) for f in frames])
    n_gt = sum(f["n_gt"] for f in frames)
    keep = s >= CONF_OP
    tpo, fpo = tp[keep].sum(), (1 - tp[keep]).sum()
    rec, pre = tpo / max(n_gt, 1), tpo / max(tpo + fpo, 1)
    f1 = 2 * rec * pre / max(rec + pre, 1e-9)
    order = np.argsort(-s)
    tpc, fpc = np.cumsum(tp[order]), np.cumsum(1 - tp[order])
    r_all, p_all = tpc / max(n_gt, 1), tpc / np.maximum(tpc + fpc, 1e-9)
    f_all = 2 * r_all * p_all / np.maximum(r_all + p_all, 1e-9)
    return dict(frames=len(frames), n_gt=n_gt, mAP50=average_precision(s, tp, n_gt),
                recall=rec, precision=pre, f1=f1, best_f1=float(f_all.max()) if len(f_all) else 0.0,
                fp_per_frame=fpo / len(frames))


def bootstrap(frames, key, n=1000, seed=42):
    """95% interval of one metric when whole frames are resampled."""
    rng = np.random.default_rng(seed)
    vals = [metrics([frames[i] for i in rng.integers(0, len(frames), len(frames))])[key]
            for _ in range(n)]
    return np.percentile(vals, [2.5, 97.5])


def cmd_report(a):
    lines = []
    for kind, title in (("val", "Doğrulama kümesi (640×640 karolar)"), ("test", "Test kümesi (test-seti, 50 görüntü, tam çözünürlük)")):
        runs = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(a.dir, kind + "_*.json")))]
        if not runs:
            continue
        lines += ["## " + title, "",
                  "| Model | mAP50 [%95 GA] | Recall | Precision | F1 | En iyi F1 | Yanlış alarm/kare |",
                  "|---|---|---|---|---|---|---|"]
        for r in runs:
            m = metrics(r["frames"])
            lo, hi = bootstrap(r["frames"], "mAP50")
            lines.append("| %s | %.3f [%.3f–%.3f] | %.3f | %.3f | %.3f | %.3f | %.2f |" % (
                r["name"], m["mAP50"], lo, hi, m["recall"], m["precision"], m["f1"], m["best_f1"], m["fp_per_frame"]))
        groups = sorted({g for r in runs for f in r["frames"] for g in f["groups"]} - {"tumu"})
        lines += ["", "Alt kümelere göre (mAP50 / recall / F1):", "",
                  "| Alt küme | Kare | Kutu | " + " | ".join(r["name"] for r in runs) + " |",
                  "|---|---|---|" + "---|" * len(runs)]
        for g in groups:
            sub = [[f for f in r["frames"] if g in f["groups"]] for r in runs]
            if not sub[0]:
                continue
            cells = []
            for fr in sub:
                m = metrics(fr)
                cells.append("%.3f / %.3f / %.3f" % (m["mAP50"], m["recall"], m["f1"]) if m["n_gt"] else
                             "yanlış alarm %.2f/kare" % m["fp_per_frame"])
            lines.append("| %s | %d | %d | %s |" % (g, len(sub[0]), sum(f["n_gt"] for f in sub[0]), " | ".join(cells)))
        lines.append("")
    with open(a.out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("\n".join(lines))


def set_score(frames):
    """mean(mAP50, recall, F1) of one image set."""
    m = metrics(frames)
    return float(np.mean([m["mAP50"], m["recall"], m["f1"]]))


def composite(val, test):
    """Selection score: mean over the two sets of mean(mAP50, recall, F1).

    Why this form: the task asks for the best mAP, recall and F1 together, and the validation and
    test sets answer different questions (in-distribution tiles vs. held-out full-resolution frames
    with fog), so both get the same weight regardless of their sizes."""
    per_set = [np.mean([m["mAP50"], m["recall"], m["f1"]]) for m in (metrics(val), metrics(test))]
    return float(np.mean(per_set))


def cmd_latency(a):
    """Median / p95 time of one 640x640 tile (single image, batch 1) through the same detector wrapper
    that `run` uses (pre-processing, network, NMS). Same machine and device for every model."""
    detector = (UltraDetector if a.kind == "ultra" else YoloxDetector)(a.weights, a.device)
    img = read_image(load_set("test", a.data)[0][1])
    tile = img[:TILE, :TILE]
    for _ in range(30):                       # warm-up (CUDA initialisation, cache)
        detector([tile])
    ms = []
    for _ in range(a.runs):
        t0 = time.perf_counter()
        detector([tile])
        ms.append((time.perf_counter() - t0) * 1000)
    res = dict(name=a.name, device=str(a.device or "auto"), runs=a.runs,
               median_ms=float(np.median(ms)), p95_ms=float(np.percentile(ms, 95)))
    with open(os.path.join(a.out, "latency_%s.json" % a.name), "w", encoding="utf-8") as f:
        json.dump(res, f)
    print("%s: median %.2f ms, p95 %.2f ms" % (a.name, res["median_ms"], res["p95_ms"]))


def cmd_select(a):
    """Paired bootstrap on the composite score: the same resampled images are used for every model,
    so the interval of a difference reflects the models, not the sample."""
    names = sorted(os.path.basename(p)[4:-5] for p in glob.glob(os.path.join(a.dir, "val_*.json")))
    names = [n for n in names if os.path.exists(os.path.join(a.dir, "test_%s.json" % n))]
    val = {n: json.load(open(os.path.join(a.dir, "val_%s.json" % n)))["frames"] for n in names}
    test = {n: json.load(open(os.path.join(a.dir, "test_%s.json" % n)))["frames"] for n in names}
    rng = np.random.default_rng(42)
    nv, nt = len(next(iter(val.values()))), len(next(iter(test.values())))
    point = {n: composite(val[n], test[n]) for n in names}
    boot = {n: [] for n in names}
    for _ in range(a.rounds):
        iv, it = rng.integers(0, nv, nv), rng.integers(0, nt, nt)
        for n in names:
            boot[n].append(composite([val[n][i] for i in iv], [test[n][i] for i in it]))
    boot = {n: np.array(v) for n, v in boot.items()}
    best = max(names, key=point.get)
    lines = ["## Nihai model seçimi", "",
             "Seçim ölçütü: her kümede (doğrulama, test) mAP50, recall ve F1'in ortalaması; iki kümenin ortalaması.",
             "Aralıklar, görüntüler yeniden örneklenerek (%d tur, aynı örnek tüm modellere) hesaplandı." % a.rounds, "",
             "| Model | Bileşik skor [%95 GA] | Doğrulama (mAP50 / R / F1) | Test (mAP50 / R / F1) | Farkın %95 GA'sı (lidere göre) |",
             "|---|---|---|---|---|"]
    ties = []
    for n in sorted(names, key=point.get, reverse=True):
        mv, mt = metrics(val[n]), metrics(test[n])
        lo, hi = np.percentile(boot[n], [2.5, 97.5])
        if n == best:
            diff = "(lider)"
        else:
            d = boot[best] - boot[n]
            dlo, dhi = np.percentile(d, [2.5, 97.5])
            diff = "%+.3f … %+.3f" % (dlo, dhi)
            if dlo <= 0:
                ties.append(n)
        lines.append("| %s | %.3f [%.3f–%.3f] | %.3f / %.3f / %.3f | %.3f / %.3f / %.3f | %s |" % (
            n, point[n], lo, hi, mv["mAP50"], mv["recall"], mv["f1"], mt["mAP50"], mt["recall"], mt["f1"], diff))
    gap = {n: abs(set_score(val[n]) - set_score(test[n])) for n in names}
    lat = {}
    for n in names:
        fp = os.path.join(a.dir, "latency_%s.json" % n)
        if os.path.exists(fp):
            lat[n] = json.load(open(fp))["median_ms"]
    candidates = [best] + ties            # lider ve ondan ayırt edilemeyenler
    lines += ["", "**Lider:** %s (bileşik skor %.3f)." % (best, point[best])]
    if not ties:
        winner = best
        lines.append("Lider, tüm modellerden istatistiksel olarak ayrılıyor; seçim: **%s**." % winner)
    else:
        lines += ["Fark aralığı 0'ı içeren (ayırt edilemeyen) modeller: %s." % ", ".join(ties), "",
                  "Eşitlik bozucu sıra (bu sıra Ultralytics sonuçları görüldükten sonra, YOLOX sonuçlarından önce belirlendi; bkz. results/README.md):",
                  "1. Doğrulama ile test skoru arasındaki fark küçük olan (daha tutarlı); fark 0,01'den az ise eşit sayılır.",
                  "2. Eşitse tek 640×640 karede daha düşük çıkarım süresi.", "",
                  "| Model | Doğrulama–test farkı | Çıkarım (ms, medyan) |", "|---|---|---|"]
        for n in candidates:
            lines.append("| %s | %.3f | %s |" % (n, gap[n], "%.2f" % lat[n] if n in lat else "ölçülmedi"))
        min_gap = min(gap[n] for n in candidates)
        close = [n for n in candidates if gap[n] - min_gap < 0.01]
        winner = min(close, key=lambda n: lat.get(n, float("inf"))) if len(close) > 1 else close[0]
        lines += ["", "Seçim: **%s**." % winner]
    with open(a.out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("\n".join(lines))


def cmd_threshold(a):
    """Bir modelin güven eşiği taraması: doğrulama ve test için recall / precision / F1 / yanlış alarm."""
    sets = {k: json.load(open(os.path.join(a.dir, "%s_%s.json" % (k, a.name))))["frames"] for k in ("val", "test")}

    def at(frames, thr):
        s = np.concatenate([np.array(f["scores"], np.float32) for f in frames])
        tp = np.concatenate([np.array(f["tp"], np.float32) for f in frames])
        n = sum(f["n_gt"] for f in frames)
        keep = s >= thr
        hit = tp[keep].sum()
        rec, pre = hit / max(n, 1), hit / max(keep.sum(), 1)
        return rec, pre, 2 * rec * pre / max(rec + pre, 1e-9), (keep.sum() - hit) / len(frames)

    lines = ["# Güven eşiği taraması: %s" % a.name, "",
             "| Eşik | Doğrulama recall | Doğrulama precision | Doğrulama F1 | Doğrulama yanlış alarm/karo | "
             "Test recall | Test precision | Test F1 | Test yanlış alarm/görüntü |", "|---|---|---|---|---|---|---|---|---|"]
    for thr in (0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.60):
        v, t = at(sets["val"], thr), at(sets["test"], thr)
        lines.append("| %.2f | %.3f | %.3f | %.3f | %.2f | %.3f | %.3f | %.3f | %.2f |" % ((thr,) + v + t))
    open(a.out, "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run")
    for arg in ("--name", "--kind", "--weights", "--set", "--data", "--out"):
        r.add_argument(arg, required=True)
    r.add_argument("--device", default=None, help="cpu, 0, ... (default: automatic)")
    r.add_argument("--limit", type=int, default=0, help="only the first N images (smoke test)")
    p = sub.add_parser("report")
    p.add_argument("--dir", required=True)
    p.add_argument("--out", required=True)
    l = sub.add_parser("latency")
    for arg in ("--name", "--kind", "--weights", "--data", "--out"):
        l.add_argument(arg, required=True)
    l.add_argument("--device", default=None)
    l.add_argument("--runs", type=int, default=200)
    q = sub.add_parser("select")
    q.add_argument("--dir", required=True)
    q.add_argument("--out", required=True)
    q.add_argument("--rounds", type=int, default=1000)
    th = sub.add_parser("threshold")
    th.add_argument("--dir", required=True)
    th.add_argument("--name", required=True)
    th.add_argument("--out", required=True)
    a = ap.parse_args()
    {"run": cmd_run, "report": cmd_report, "select": cmd_select, "latency": cmd_latency,
     "threshold": cmd_threshold}[a.command](a)


if __name__ == "__main__":
    main()
