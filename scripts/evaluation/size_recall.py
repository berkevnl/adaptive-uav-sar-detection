"""Kutu yüksekliğine göre recall: model hangi boyutta insanları kaçırıyor?

Kullanım (proje kökünden):
  python scripts/evaluation/size_recall.py --weights <ağırlık.pt> --val <yeni_dataset> --test <test-seti> --out <rapor.md>
Boyut: kutunun uzun kenarı, piksel. Eşleşme: IoU 0,5. Dilimleme ve NMS ortak değerlendirici ile aynıdır.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compare_models as cm  # noqa: E402

BINS = ((0, 16, "<16"), (16, 32, "16-32"), (32, 64, "32-64"), (64, 1e9, ">64"))
CONFS = (0.25, 0.40)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    det = cm.UltraDetector(a.weights, a.device)
    lines = ["# Boyuta göre recall", "",
             "| Küme | Eşik | " + " | ".join("%s px" % b[2] for b in BINS) + " |", "|---|---|---|---|---|---|"]
    counts = {}
    for kind, data in (("val", a.val), ("test", a.test)):
        hits = {c: [0] * len(BINS) for c in CONFS}
        total = [0] * len(BINS)
        for _, ip, lp in cm.load_set(kind, data):
            img = cm.read_image(ip)
            gt = cm.read_labels(lp, img.shape[1], img.shape[0])
            b, s = cm.nms_keep(*cm.detect_frame(det, img), cm.NMS_IOU)
            for gb in gt:
                size = max(gb[2] - gb[0], gb[3] - gb[1])
                i = next(j for j, (lo, hi, _) in enumerate(BINS) if lo <= size < hi)
                total[i] += 1
                for c in CONFS:
                    kept = b[s >= c]
                    if len(kept) and cm._iou(gb[None], kept).max() >= 0.5:
                        hits[c][i] += 1
        counts[kind] = total
        for c in CONFS:
            lines.append("| %s | %.2f | %s |" % (kind, c, " | ".join(
                "%d/%d = %.2f" % (hits[c][i], total[i], hits[c][i] / total[i]) if total[i] else "yok"
                for i in range(len(BINS)))))
    open(a.out, "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
