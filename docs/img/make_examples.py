"""README örnek çıktılarını üretir: test kümesinden temiz / hafif / orta / yoğun sisli birer görüntü.

Seçim kuralı (elle seçim yok): her sis düzeyinden, doğal sırayla İLK insanlı görüntü.
Çıkarım standart çalışma biçimiyle yapılır (ham görüntü, dilimleme); HUD'lu çıktı 1100 px'e küçültülür.

Kullanım (proje kökünden):
  python docs/img/make_examples.py --data <test-seti> [--weights results/training/yolo26n/weights/yolo26n_final.pt] [--device 0]
"""
import argparse
import glob
import os
import re
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from imgproc.hud import annotate  # noqa: E402
from pipeline import Pipeline, read_frames  # noqa: E402


def natural(path):
    return [int(s) if s.isdigit() else s for s in re.split(r"(\d+)", os.path.basename(path))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--weights", default=os.path.join(ROOT, "results", "training", "yolo26n", "weights", "yolo26n_final.pt"))
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default=os.path.join(ROOT, "docs", "img", "ornekler"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    pipe = Pipeline(a.weights, "tiled", "none", 1, device=a.device)
    for level in ("temiz", "hafif", "orta", "yogun"):
        for path in sorted(glob.glob(os.path.join(a.data, "goruntuler", level + "-*.jpg")), key=natural):
            lab = path.replace("goruntuler", "etiketler")[:-4] + ".txt"
            n_gt = sum(1 for line in open(lab, encoding="utf-8") if line.strip())
            if n_gt == 0:
                continue
            frame = next(read_frames(path)[0])[1]
            boxes, scores, info = pipe.process(frame)
            out = annotate(frame, boxes, info, hud_scale=1.7)
            s = 1100 / out.shape[1]
            out = cv2.resize(out, (1100, int(out.shape[0] * s)), interpolation=cv2.INTER_AREA)
            name = "%s.jpg" % level
            cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 86])[1].tofile(os.path.join(a.out, name))
            print("%-6s %-12s etikete göre %2d insan, model %2d tespit" % (level, os.path.basename(path), n_gt, len(boxes)))
            break


if __name__ == "__main__":
    main()
