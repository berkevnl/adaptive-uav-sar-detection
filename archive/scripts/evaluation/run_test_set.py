"""Küçük YOLO etiketli test kümesi üzerinde yöntemleri çalıştırır: ham, adaptif, korumalı, füzyon.

Girdi: <dir>/images/*.jpg ve aynı adlı YOLO etiketleri (<dir>/labels/*.txt). Ad içinde "sisli" ya da
"karanlik" koşulu belirler. Çıktılar (CSV): ozet.csv (koşul bazında metrikler ve süre),
fark.csv (ham ile her yöntem arasındaki mAP50 farkı ve önyükleme güven aralığı), tespitler.csv.

Kullanım:
  python archive/scripts/evaluation/run_test_set.py --dir <test_dir> --weights <best.pt> --out <sonuc_dir>
"""
import argparse
import csv
import glob
import os
import sys
import time

import cv2
import numpy as np

SCRIPTS = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', 'scripts'))
sys.path.insert(0, SCRIPTS)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # bu klasör (ablation)
import ablation as A  # noqa: E402
from evaluation import tiling as T  # noqa: E402

METHODS = ("none", "adaptive", "guarded", "fusion")
OP_CONF = 0.25
BOOT = 2000
RNG = np.random.default_rng(42)


def load_gt(path, W, H):
    out = []
    if os.path.exists(path):
        for line in open(path, encoding="utf-8"):
            p = line.split()
            if len(p) == 5:
                _, x, y, w, h = map(float, p)
                out.append([(x - w / 2) * W, (y - h / 2) * H, (x + w / 2) * W, (y + h / 2) * H])
    return np.array(out, np.float32).reshape(-1, 4)


def condition(name):
    if "sisli" in name:
        return "sisli"
    if "karanlik" in name:
        return "karanlik"
    return "diger"


def bootstrap_diff(per_image, subset_names, method, base="none"):
    """Görüntü düzeyinde önyükleme: method ile base arasındaki mAP50 farkı."""
    n = len(subset_names)
    if n == 0:
        return None
    diffs = []
    for _ in range(BOOT):
        idx = RNG.integers(0, n, n)
        pick = [subset_names[i] for i in idx]

        def ap(m):
            rows = [per_image[(m, nm)] for nm in pick]
            s = np.concatenate([r[0] for r in rows]) if rows else np.zeros(0, np.float32)
            t = np.concatenate([r[1] for r in rows]) if rows else np.zeros(0, np.float32)
            ng = sum(r[2] for r in rows)
            return T.average_precision(s, t, ng)
        diffs.append(ap(method) - ap(base))
    diffs = np.array(diffs)
    return float(np.mean(diffs)), float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    files = sorted(glob.glob(os.path.join(args.dir, "images", "*.jpg")))
    print("görüntü:", len(files), flush=True)
    pipes = {m: A.VariantPipeline(args.weights, m, device=args.device) for m in METHODS}

    accs, per_image, timing, det_rows = {}, {}, {m: [] for m in METHODS}, []
    names_by_cond = {"sisli": [], "karanlik": [], "tum": []}
    for f in files:
        name = os.path.splitext(os.path.basename(f))[0]
        img = cv2.imread(f)
        H, W = img.shape[:2]
        gt = load_gt(os.path.join(args.dir, "labels", name + ".txt"), W, H)
        c = condition(name)
        names_by_cond.setdefault(c, []).append(name)
        names_by_cond["tum"].append(name)
        for m in METHODS:
            t0 = time.perf_counter()
            boxes, scores, info = pipes[m].process(img)
            timing[m].append((time.perf_counter() - t0) * 1000)
            for key in ((m, c, c), (m, "tum", "tum")):
                if key not in accs:
                    accs[key] = A.Acc()
                accs[key].add(boxes, scores, info, gt)
            tp = T.match_frame(boxes, scores, gt)
            per_image[(m, name)] = (scores, tp, len(gt))
            for (x1, y1, x2, y2), s in zip(boxes, scores):
                det_rows.append(dict(kare=name, kosul=c, yontem=m, x1=round(float(x1), 1), y1=round(float(y1), 1),
                                     x2=round(float(x2), 1), y2=round(float(y2), 1), skor=round(float(s), 4),
                                     secim=info.get("choice", "-")))
            print("%-30s %-9s tespit=%3d  %6.1f ms  secim=%s" % (
                name, m, int((scores >= OP_CONF).sum()), (time.perf_counter() - t0) * 1000, info.get("choice", "-")),
                flush=True)

    rows = []
    for key, acc in sorted(accs.items(), key=lambda kv: (kv[0][1], METHODS.index(kv[0][0]))):
        m, c, sub = key
        r = acc.row(m, c, sub)
        r["ort_sure_ms"] = round(float(np.mean(timing[m])), 1)
        rows.append(r)
    with open(os.path.join(args.out, "ozet.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)

    fark = []
    for cond in ("sisli", "karanlik", "tum"):
        subset = names_by_cond.get(cond, [])
        if not subset:
            continue
        for m in METHODS[1:]:
            res = bootstrap_diff(per_image, subset, m)
            if res:
                mean, lo, hi = res
                fark.append(dict(kosul=cond, yontem=m, ham_farki_ort=round(mean, 4),
                                 guven_alt=round(lo, 4), guven_ust=round(hi, 4),
                                 sifiri_kapsar=("evet" if lo <= 0 <= hi else "hayir"), kare=len(subset)))
    with open(os.path.join(args.out, "fark.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fark[0].keys())
        w.writeheader()
        w.writerows(fark)

    if det_rows:
        with open(os.path.join(args.out, "tespitler.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, det_rows[0].keys())
            w.writeheader()
            w.writerows(det_rows)

    print("\nÖZET (mAP50, recall, precision, FP/kare, ort süre ms)")
    for r in rows:
        print("%-9s %-9s %-9s mAP50 %.3f  R %.3f  P %.3f  FP/kare %.2f  %s ms" % (
            r["kosul"], r["yontem"], r["altkume"], r["mAP50"], r["recall_025"], r["precision_025"],
            r["fp_kare_025"], r["ort_sure_ms"]))
    print("\nFARK (ham'a göre, önyükleme %95)")
    for r in fark:
        print("%-9s %-9s %+.3f  [%+.3f, %+.3f]  sıfırı kapsar: %s" % (
            r["kosul"], r["yontem"], r["ham_farki_ort"], r["guven_alt"], r["guven_ust"], r["sifiri_kapsar"]))
    print("\nYazıldı:", args.out)


if __name__ == "__main__":
    main()
