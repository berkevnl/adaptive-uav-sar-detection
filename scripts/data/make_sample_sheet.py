"""Veri setinden örnek tabaka üretir: scripts/data/ornek_sis.jpg.

Sütunlar: temiz, hafif, orta, yoğun sis. Satırlar: HERIDAL, SARD. Her karo ham haliyle modele verilir;
kutular ve HUD, run.py çıktısıyla aynı biçimde çizilir. Her hücre için doğrulama karolarından, isim sırasıyla
ilk uygun insanlı karo seçilir (elle seçim yok). "Uygun": HUD'un ölçtüğü düzey, karonun sis kalınlığından
(t) beklenen düzeyle aynı.

Kullanım (proje kökünden):
  python scripts/data/make_sample_sheet.py --data <yeni_dataset> --weights <ağırlık.pt> [--device 0]
"""
import argparse
import csv
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # scripts/ kökü

from imgproc.hud import annotate, condition  # noqa: E402
from pipeline import Pipeline  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_WEIGHTS = os.path.join(ROOT, "results", "training", "yolo26n", "weights", "yolo26n_final.pt")
COLUMNS = ("Temiz", "Sisli · Hafif", "Sisli · Orta", "Sisli · Yoğun")
SOURCES = ("her", "sard")


def expected(row):
    """Karonun sis kalınlığı t'den beklenen HUD etiketi (hafif: t >= 0,6; orta: 0,45-0,6; yoğun: < 0,45)."""
    if row["kosul"] == "temiz":
        return COLUMNS[0]
    t = float(row["t"])
    return COLUMNS[1] if t >= 0.6 else COLUMNS[2] if t >= 0.45 else COLUMNS[3]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--weights", default=DEFAULT_WEIGHTS)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "ornek_sis.jpg"))
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    with open(os.path.join(args.data, "manifest.csv"), encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f)
                if r["bolme"] == "val" and r["kosul"] in ("temiz", "sis_ham") and int(r["kutu"]) > 0]
    rows.sort(key=lambda r: r["dosya"])
    pipe = Pipeline(args.weights, "tiled", "none", 1, device=args.device)

    sheet = []
    for src in SOURCES:
        line = []
        for col in COLUMNS:
            for r in (r for r in rows if r["kaynak"] == src and expected(r) == col):
                path = os.path.join(args.data, "images", "val", r["dosya"] + ".jpg")
                img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
                if condition(img)[0] != col:
                    continue
                boxes, _, info = pipe.process(img)
                line.append(annotate(img, boxes, info))
                print("%-4s %-14s %s  tespit=%d" % (src, col, r["dosya"], len(boxes)))
                break
            else:
                raise SystemExit("Uygun karo bulunamadı: %s %s" % (src, col))
        sheet.append(np.hstack(line))
    ok, buf = cv2.imencode(".jpg", np.vstack(sheet), [cv2.IMWRITE_JPEG_QUALITY, 90])
    buf.tofile(args.out)
    print("Yazıldı:", args.out)


if __name__ == "__main__":
    main()
