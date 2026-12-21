"""Küçültülmüş ek geçiş deneyi: yakın, büyük görünen insanlar için görüntüyü küçültüp modele ikinci kez vermek.

Model çoğunlukla küçük görünen insanlarla eğitildi. Büyük görünen insan kaçırılıyorsa, kareyi s kat küçültüp aynı
dilimleme ve tespitle taramak onu eğitim ölçeğine yaklaştırabilir. Küçültülen karolar 640×640'a gri dolguyla
tamamlanır, böylece Ultralytics onları yeniden büyütmez.

Varyantlar: ölçek 1 (temel), yalnızca küçültülmüş, temel + küçültülmüş geçişin NMS ile birleşimi, ve ikinci geçişten
yalnızca büyük kutuların (en az 96 px) alındığı birleşim.
Kullanım: python scripts/evaluation/scale_pass.py --weights <ağırlık.pt> --val <yeni_dataset> --test <test-seti> --out <rapor.md>
"""
import argparse
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compare_models as cm  # noqa: E402

SCALES = (0.75, 0.5)
BIG_PX = 96   # "büyük" varyantında ikinci geçişten yalnızca bu uzunluktan büyük kutular alınır
BINS = ((0, 64, "<64"), (64, 128, "64-128"), (128, 1e9, ">128"))


class Padded:
    """Karoyu 640×640'a gri dolguyla tamamlar; kutular dolgudan etkilenmez (dolgu sağ ve alttadır)."""

    def __init__(self, det):
        self.det = det

    def __call__(self, tiles):
        out = []
        for t in tiles:
            c = np.full((cm.TILE, cm.TILE, 3), 114, np.uint8)
            c[:t.shape[0], :t.shape[1]] = t
            out.append(c)
        res = self.det(out)
        return [(np.clip(b, 0, [t.shape[1], t.shape[0], t.shape[1], t.shape[0]]), s) for (b, s), t in zip(res, tiles)]


def detect_at(det, img, s):
    small = img if s == 1 else cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    b, sc = cm.detect_frame(det, small)
    return (b / s).astype(np.float32), sc.astype(np.float32)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    det = Padded(cm.UltraDetector(a.weights, a.device))
    names = ["temel"] + ["yalnız %.2f" % s for s in SCALES] + ["temel+%.2f" % s for s in SCALES] + ["temel+%.2f büyük" % s for s in SCALES]
    lines = ["# Küçültülmüş ek geçiş", ""]
    for kind, data in (("val", a.val), ("test", a.test)):
        frames = {n: [] for n in names}
        hits = {n: [0] * len(BINS) for n in names}
        total = [0] * len(BINS)
        for groups, ip, lp in cm.load_set(kind, data):
            img = cm.read_image(ip)
            gt = cm.read_labels(lp, img.shape[1], img.shape[0])
            base = detect_at(det, img, 1.0)
            cand = {"temel": base}
            for s in SCALES:
                cand["yalnız %.2f" % s] = detect_at(det, img, s)
                cand["temel+%.2f" % s] = (np.concatenate([base[0], cand["yalnız %.2f" % s][0]]),
                                          np.concatenate([base[1], cand["yalnız %.2f" % s][1]]))
            for s in SCALES:
                sb, ss = cand["yalnız %.2f" % s]
                big = np.maximum(sb[:, 2] - sb[:, 0], sb[:, 3] - sb[:, 1]) >= BIG_PX if len(sb) else np.zeros(0, bool)
                cand["temel+%.2f büyük" % s] = (np.concatenate([base[0], sb[big]]), np.concatenate([base[1], ss[big]]))
            for gb in gt:
                size = max(gb[2] - gb[0], gb[3] - gb[1])
                total[next(j for j, (lo, hi, _) in enumerate(BINS) if lo <= size < hi)] += 1
            for n, (b, sc) in cand.items():
                b, sc = cm.nms_keep(b.astype(np.float32), sc.astype(np.float32), cm.NMS_IOU)
                frames[n].append(dict(groups=groups, n_gt=len(gt), scores=sc.tolist(), tp=cm.match_frame(b, sc, gt).tolist()))
                kept = b[sc >= cm.CONF_OP]
                for gb in gt:
                    size = max(gb[2] - gb[0], gb[3] - gb[1])
                    if len(kept) and cm._iou(gb[None], kept).max() >= 0.5:
                        hits[n][next(j for j, (lo, hi, _) in enumerate(BINS) if lo <= size < hi)] += 1
        lines += ["## %s" % ("Doğrulama" if kind == "val" else "Test"), "",
                  "| Varyant | mAP50 | Recall | Precision | F1 | Yanlış alarm/kare | Fark mAP50 [%95] | " +
                  " | ".join("recall %s px" % b[2] for b in BINS) + " |", "|---|---|---|---|---|---|---|---|---|---|"]
        rng = np.random.default_rng(42)
        idx = [rng.integers(0, len(frames["temel"]), len(frames["temel"])) for _ in range(500)]
        for n in names:
            m = cm.metrics(frames[n])
            if n == "temel":
                diff = "-"
            else:
                d = [cm.metrics([frames[n][i] for i in ix])["mAP50"] - cm.metrics([frames["temel"][i] for i in ix])["mAP50"] for ix in idx]
                diff = "%+.3f [%+.3f, %+.3f]" % (m["mAP50"] - cm.metrics(frames["temel"])["mAP50"], *np.percentile(d, [2.5, 97.5]))
            lines.append("| %s | %.3f | %.3f | %.3f | %.3f | %.2f | %s | %s |" % (
                n, m["mAP50"], m["recall"], m["precision"], m["f1"], m["fp_per_frame"], diff,
                " | ".join("%d/%d = %.2f" % (hits[n][i], total[i], hits[n][i] / max(total[i], 1)) for i in range(len(BINS)))))
        lines.append("")
    open(a.out, "w", encoding="utf-8").write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
