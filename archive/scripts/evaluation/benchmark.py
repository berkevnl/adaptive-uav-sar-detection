"""Speed and image-quality measurement of the enhancement modules.

Usage: python benchmark.py --heridal <voc> --sard <sard> --data <dataset> --out <report.md>
Samples are cut only from the clean sources, from training-split tiles that contain people.
"""
import argparse
import csv
import os
import platform
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', 'scripts')))  # scripts/ root

from data import prepare_dataset as prep  # noqa: E402
from imgproc.degrade import add_haze, add_low_light  # noqa: E402
from imgproc.enhance import CLAHE, DCP, fast_dcp, lab_clahe  # noqa: E402

PER_SOURCE = 60  # samples per source


def samples(args):
    """Returns (clean, hazy, dark, boxes) tuples for random person tiles from both sources."""
    with open(os.path.join(args.data, "manifest.csv"), encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["bolme"] == "train" and r["kutu"] != "0"]
    src = {("her", os.path.basename(i["path"])): i for i in prep.load_heridal(args.heridal)}
    src.update({("sard", os.path.basename(i["path"])): i for i in prep.load_sard(args.sard)})
    rng = np.random.default_rng(2026)
    out = []
    for source in ("sard", "her"):
        sub = [r for r in rows if r["kaynak"] == source]
        for k in rng.choice(len(sub), PER_SOURCE, replace=False):
            r = sub[k]
            item = src[(source, r["orijinal"])]
            img = prep.read_image(item["path"])
            if item["scale"] != 1.0:
                img = cv2.resize(img, item["size"], interpolation=cv2.INTER_AREA)
            x, y = int(r["x"]), int(r["y"])
            clean = img[y:y + 640, x:x + 640].copy()
            boxes = [list(map(float, l.split()))[1:] for l in prep.yolo_lines(item, (x, y))]
            out.append((clean, add_haze(clean, rng)[0], add_low_light(clean, rng)[0], boxes))
    return out


def ssim(a, b):
    """Single-scale SSIM on grayscale images with a Gaussian window."""
    a = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY).astype(np.float64)
    b = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY).astype(np.float64)

    def g(x):
        return cv2.GaussianBlur(x, (11, 11), 1.5)

    ma, mb = g(a), g(b)
    va, vb, cov = g(a * a) - ma * ma, g(b * b) - mb * mb, g(a * b) - ma * mb
    return float((((2 * ma * mb + 6.5025) * (2 * cov + 58.5225)) /
                  ((ma * ma + mb * mb + 6.5025) * (va + vb + 58.5225))).mean())


def person_contrast(img, boxes):
    """Mean absolute difference between the inside of each box and a surrounding ring, divided by the region's std."""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    values = []
    for cx, cy, w, h in boxes:
        x0, x1, y0, y1 = [int(round(v * 640)) for v in
                          (cx - w / 2, cx + w / 2, cy - h / 2, cy + h / 2)]
        pw, ph = (x1 - x0) // 2 + 4, (y1 - y0) // 2 + 4
        outer = g[max(0, y0 - ph):y1 + ph, max(0, x0 - pw):x1 + pw]
        inner = g[y0:y1, x0:x1]
        if inner.size and outer.size > inner.size:
            ring = (outer.sum() - inner.sum()) / (outer.size - inner.size)
            values.append(abs(inner.mean() - ring) / (outer.std() + 1))
    return np.mean(values) if values else np.nan


def quality(data, index, fn):
    """Mean (PSNR, SSIM, person contrast) of fn(input[index]) against the clean reference."""
    v = []
    for s in data:
        out = fn(s[index])
        v.append((cv2.PSNR(out, s[0]), ssim(out, s[0]), person_contrast(out, s[3])))
    return np.nanmean(v, axis=0)


def timing(images, fn):
    """Median and 95th-percentile latency in milliseconds (10 warm-up runs, then 3 passes)."""
    for img in images[:10]:
        fn(img)
    t = []
    for _ in range(3):
        for img in images:
            start = time.perf_counter()
            fn(img)
            t.append((time.perf_counter() - start) * 1000)
    return float(np.median(t)), float(np.percentile(t, 95))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for arg in ("--heridal", "--sard", "--data", "--out"):
        ap.add_argument(arg, required=True)
    args = ap.parse_args()
    data = samples(args)
    lines = ["# Iyilestirme modulleri: sure ve kalite", "",
             "- Islemci: %s (%d is parcacigi), OpenCV %s" % (
                 platform.processor(), os.cpu_count(), cv2.__version__),
             "- Ornek: %d egitim karosu (640x640), yarisi SARD yarisi HERIDAL" % len(data),
             "- Fast DCP: %s" % DCP, "- LAB-CLAHE: %s" % CLAHE, "",
             "## Sure (hedef: <= 10 ms/kare)", "",
             "| Modul | Is parcacigi | Medyan ms | p95 ms |", "|---|---|---|---|"]
    default_threads = cv2.getNumThreads()
    for threads in (default_threads, 1):
        cv2.setNumThreads(threads)
        for name, fn, k in (("Fast DCP", fast_dcp, 1), ("LAB-CLAHE", lab_clahe, 2)):
            med, p95 = timing([s[k] for s in data], fn)
            lines.append("| %s | %d | %.2f | %.2f |" % (name, threads, med, p95))
    cv2.setNumThreads(default_threads)
    lines += ["", "## Kalite (temiz orijinale gore)", "",
              "| Girdi | PSNR (dB) | SSIM | Kisi kontrasti |", "|---|---|---|---|"]
    for name, k, fn in (("Temiz (referans)", 0, None), ("Sisli", 1, None),
                        ("Sisli + Fast DCP", 1, fast_dcp), ("Karanlik", 2, None),
                        ("Karanlik + LAB-CLAHE", 2, lab_clahe)):
        p, s, c = quality(data, k, fn or (lambda x: x))
        psnr = "-" if k == 0 else "%.2f" % p
        lines.append("| %s | %s | %.3f | %.3f |" % (name, psnr, s, c))
    text = "\n".join(lines) + "\n"
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(text)
    print(text)


if __name__ == "__main__":
    main()
