"""H5 ablasyonu: iyileştirme yöntemlerinin tam kare tespite etkisi (eşleştirilmiş ölçüm).

Yöntemler (aynı kare, aynı karolar, yalnızca iyileştirme farklı):
  none      ham (iyileştirme yok)
  dcp       her karoya Fast DCP (seçim yok)
  clahe     her karoya LAB-CLAHE (seçim yok)
  adaptive  kural tabanlı seçim (pipeline.py, önerilen hat)

Koşullar:
  temiz     orijinal kare
  sis       sentetik sis (Koschmieder, imgproc/degrade.py)
  karanlik  sentetik düşük ışık (gama + gürültü)
Bozulma her kare için sabit tohumla üretilir: dört yöntem aynı bozulmuş girdiyi görür.

Alt kümeler:
  sard_val      manifestteki SARD doğrulama kareleri
  heridal_holdout  eğitimde görülmeyen 4 HERIDAL sahnesi (32 kare)
  (HERIDAL doğrulama kaynağı yerelde yok; bu yüzden kullanılmadı.)

Ölçütler: tam kare mAP50 (tiling.py ile aynı eşleştirme) ve conf 0.25'te recall, precision,
kare başına yanlış alarm, ayrıca iyileştirilen karo oranı (yöntemin gerçekte uygulandığını gösterir).

Kullanım (proje kökünden):
  PROJECT_ROOT=<proje> HERIDAL_FULL_ROOT=<heridal_voc> python archive/scripts/evaluation/ablation.py \
      --weights <best.pt> --out archive/experiments/ablation/ablation.csv [--limit N]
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

from evaluation import tiling as T  # noqa: E402  (yollar, kare yükleme, eşleştirme, AP)
from imgproc.degrade import add_haze, add_low_light  # noqa: E402
from pipeline import Pipeline  # noqa: E402
from imgproc.select_enhancement import DARK, NET  # noqa: E402

DEFAULT_METHODS = ("none", "dcp", "clahe", "adaptive")
ALL_METHODS = DEFAULT_METHODS + ("clahe_dn", "adaptive_dn", "adaptive_strong", "guarded", "fusion")
FUSION_ONLY_MIN = 0.4   # füzyon: yalnızca bir görüşte bulunan kutu bu skoru geçerse tutulur
FUSION_IOU = 0.5        # füzyon: iki görüşteki kutular bu IoU'da eşleşir


def fuse(b1, s1, b2, s2):
    """Ham (1) ve iyileştirilmiş (2) tespitleri birleştirir. İki görüşte eşleşen kutu, skorların
    ortalamasıyla tutulur; yalnızca birinde olan kutu FUSION_ONLY_MIN'i geçerse tutulur."""
    if len(b1) == 0 and len(b2) == 0:
        return np.zeros((0, 4), np.float32), np.zeros(0, np.float32)
    M = T._iou(b1, b2) if len(b1) and len(b2) else np.zeros((len(b1), len(b2)), np.float32)
    used2 = np.zeros(len(b2), bool)
    out_b, out_s = [], []
    for i in np.argsort(-s1):
        if len(b2):
            cand = np.where(~used2)[0]
            if len(cand):
                j = cand[np.argmax(M[i][cand])]
                if M[i][j] >= FUSION_IOU:
                    used2[j] = True
                    out_b.append((b1[i] + b2[j]) / 2)
                    out_s.append((s1[i] + s2[j]) / 2)
                    continue
        if s1[i] >= FUSION_ONLY_MIN:
            out_b.append(b1[i]); out_s.append(s1[i])
    for j in np.where(~used2)[0]:
        if s2[j] >= FUSION_ONLY_MIN:
            out_b.append(b2[j]); out_s.append(s2[j])
    if not out_b:
        return np.zeros((0, 4), np.float32), np.zeros(0, np.float32)
    return np.array(out_b, np.float32), np.array(out_s, np.float32)
STRONG_HAZE = 0.30   # adaptive_strong: sis yalnızca karanlık kanal ölçütü bu değeri aşarsa uygulanır (varsayılan 0,21)


def denoise(img):
    """Karanlık karoda CLAHE'den önce hafif gürültü azaltma (kenarları korur)."""
    return cv2.bilateralFilter(img, 5, 25, 5)


class VariantPipeline(Pipeline):
    """Pipeline'ın varyantları. clahe_dn / adaptive_dn: karanlık karoda CLAHE'den önce gürültü azaltma.
    adaptive_strong: sis eşiği yükseltilmiş seçim."""

    def __init__(self, weights, name, device=None):
        base = {"clahe_dn": "clahe", "adaptive_dn": "adaptive", "adaptive_strong": "adaptive",
                "guarded": "adaptive", "fusion": "adaptive"}.get(name, name)
        super().__init__(weights, "tiled", base, hysteresis=1, conf=0.001, device=device)
        self.name = name
        if name == "adaptive_strong":
            self.selector.thr = dict(self.selector.thr, t_haze=STRONG_HAZE)
        if name in ("guarded", "fusion"):
            self.raw = Pipeline(weights, "tiled", "none", hysteresis=1, conf=0.001, device=device)

    def _enhance(self, img, cls):
        if self.name in ("clahe_dn", "adaptive_dn") and cls == DARK:
            img = denoise(img)
        return super()._enhance(img, cls)

    def process(self, frame):
        """Korumalı mod: sis/karanlık işareti yoksa ham; varsa ham ve iyileştirilmiş çıkarımın
        güven skorları toplamı yüksek olan sonuç (tespit tabanlı karar). Diğer yöntemler değişmez."""
        if self.name not in ("guarded", "fusion"):
            return super().process(frame)
        if self._decide(frame)["class"] == NET:
            boxes, scores, info = self.raw.process(frame)
            info["choice"] = "ham"
            return boxes, scores, info
        b_raw, s_raw, i_raw = self.raw.process(frame)
        b_enh, s_enh, i_enh = super().process(frame)
        if self.name == "fusion":
            b, s = fuse(b_raw, s_raw, b_enh, s_enh)
            b, s = T.nms_keep(b, s, 0.3)
            i_enh["choice"] = "fuzyon"
            return b, s, i_enh
        v_raw = float(s_raw[s_raw >= OP_CONF].sum())
        v_enh = float(s_enh[s_enh >= OP_CONF].sum())
        if v_enh > v_raw:
            i_enh["choice"] = "iyilestirilmis"
            return b_enh, s_enh, i_enh
        i_raw["choice"] = "ham"
        return b_raw, s_raw, i_raw
CONDITIONS = ("temiz", "sis", "karanlik")
OP_CONF = 0.25     # işletme eşiği (nihai ayar)
NMS_IOU = 0.3      # karolar arası NMS (nihai ayar)
SEED_BASE = 1000   # bozulma tohumu = SEED_BASE + kare indeksi


def sard_specs():
    rows = list(csv.DictReader(open(T.MANIFEST, encoding="utf-8")))
    names = sorted({r["orijinal"] for r in rows if r["bolme"] == "val" and r["kaynak"] == "sard"})
    out = []
    for name in names:
        split = next(s for s in ["train", "valid", "test"] if os.path.exists("%s/%s/images/%s" % (T.SARD, s, name)))
        out.append(("sard_val", name, split))
    return out


def holdout_specs():
    out = []
    for p in sorted(glob.glob(T.HERIDAL_FULL + "/JPEGImages/*.jpg")):
        name = os.path.basename(p)
        if name.split("_")[1] in T.HOLDOUT_SCENES and os.path.exists(T.HERIDAL_FULL + "/Annotations/" + name[:-4] + ".xml"):
            out.append(("heridal_holdout", name, None))
    return out


def load(spec):
    group, name, split = spec
    if group == "sard_val":
        img = cv2.imread("%s/%s/images/%s" % (T.SARD, split, name))
        H, W = img.shape[:2]
        gt = T._yolo_boxes("%s/%s/labels/%s.txt" % (T.SARD, split, name[:-4]), W, H)
    else:
        img, gt = T._heridal(T.HERIDAL_FULL, name)
    return img, gt


def degrade(img, cond, idx):
    if cond == "temiz":
        return img
    rng = np.random.default_rng(SEED_BASE + idx)
    fn = add_haze if cond == "sis" else add_low_light
    out, _ = fn(img, rng)
    return out


class Acc:
    """Bir (yöntem, koşul, alt küme) için toplayıcı."""

    def __init__(self):
        self.scores, self.tp = [], []
        self.n_gt = self.frames = 0
        self.op_tp = self.op_fp = self.op_gt = 0
        self.tiles = self.tiles_enh = 0

    def add(self, boxes, scores, info, gt):
        tp = T.match_frame(boxes, scores, gt)
        m = scores >= OP_CONF
        tp_op = T.match_frame(boxes[m], scores[m], gt)
        self.scores.append(scores)
        self.tp.append(tp)
        self.n_gt += len(gt)
        self.frames += 1
        self.op_tp += int(tp_op.sum())
        self.op_fp += int(m.sum() - tp_op.sum())
        self.op_gt += len(gt)
        counts = info["methods"]
        total = sum(counts.values())
        self.tiles += total
        self.tiles_enh += total - counts.get("yok", 0)

    def row(self, method, cond, subset):
        s = np.concatenate(self.scores) if self.scores else np.zeros(0, np.float32)
        t = np.concatenate(self.tp) if self.tp else np.zeros(0, np.float32)
        return dict(
            yontem=method, kosul=cond, altkume=subset,
            mAP50=round(T.average_precision(s, t, self.n_gt), 4),
            recall_025=round(self.op_tp / max(self.op_gt, 1), 4),
            precision_025=round(self.op_tp / max(self.op_tp + self.op_fp, 1), 4),
            fp_kare_025=round(self.op_fp / max(self.frames, 1), 2),
            iyilestirilen_karo_orani=round(self.tiles_enh / max(self.tiles, 1), 3),
            kare=self.frames, gt=self.n_gt,
        )


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default=None)
    ap.add_argument("--limit", type=int, default=0, help="her alt kümeden ilk N kare (sınama için)")
    ap.add_argument("--methods", default=",".join(DEFAULT_METHODS),
                    help="virgülle ayrılmış yöntemler: " + ",".join(ALL_METHODS))
    args = ap.parse_args()
    methods = args.methods.split(",")
    unknown = [m for m in methods if m not in ALL_METHODS]
    if unknown:
        sys.exit("Bilinmeyen yöntem: %s" % unknown)

    specs = sard_specs() + holdout_specs()
    if args.limit:
        specs = [s for s in specs if s[0] == "sard_val"][:args.limit] + \
                [s for s in specs if s[0] == "heridal_holdout"][:args.limit]
    print("Kare sayısı: sard_val=%d, heridal_holdout=%d" % (
        sum(s[0] == "sard_val" for s in specs), sum(s[0] == "heridal_holdout" for s in specs)), flush=True)

    pipes = {m: VariantPipeline(args.weights, m, device=args.device) for m in methods}
    accs = {}  # (yöntem, koşul, alt küme) -> Acc

    def acc(key):
        if key not in accs:
            accs[key] = Acc()
        return accs[key]

    t_start = time.time()
    for idx, spec in enumerate(specs):
        group = spec[0]
        img, gt = load(spec)
        for cond in CONDITIONS:
            frame = degrade(img, cond, idx)
            for m in methods:
                boxes, scores, info = pipes[m].process(frame)
                for subset in (group, "all"):
                    acc((m, cond, subset)).add(boxes, scores, info, gt)
        if (idx + 1) % 25 == 0 or idx + 1 == len(specs):
            print("  %d/%d kare, %.0f sn" % (idx + 1, len(specs), time.time() - t_start), flush=True)

    rows = [a.row(*key) for key, a in sorted(accs.items(), key=lambda kv: (kv[0][2], kv[0][1], methods.index(kv[0][0])))]
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    print("Yazıldı:", args.out)
    for r in rows:
        print("%-12s %-9s %-16s mAP50 %.4f  R %.3f  P %.3f  FP/kare %.2f  iyilestirilen %.3f" % (
            r["altkume"], r["kosul"], r["yontem"], r["mAP50"], r["recall_025"], r["precision_025"],
            r["fp_kare_025"], r["iyilestirilen_karo_orani"]))


if __name__ == "__main__":
    main()
