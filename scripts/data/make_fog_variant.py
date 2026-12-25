"""Test kümesinin sisli görüntülerini, eğitimdekinden farklı bir sis üretimiyle yeniden oluşturur.

Girdi: test-seti (etiketler ve sissiz görüntüler) ile aynı karelerin sissiz halleri (<ad>.png).
Temiz görüntüler ve bütün etiketler değiştirilmeden kopyalanır; sisli olanlar sissiz kareden baştan üretilir.
Ayarlar ve tohum, modeller bu kümede çalıştırılmadan önce sabitlendi. Parametreler <out>/sis.csv dosyasına yazılır.

Kullanım (proje kökünden):
  python scripts/data/make_fog_variant.py --test <test-seti> --clean <sissiz kareler> --out <test-seti-farkli-sis>
"""
import argparse
import csv
import glob
import os
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from imgproc.degrade import add_varied_haze  # noqa: E402

SEED = 2027
T_MEAN = {"hafif": (0.60, 0.75), "orta": (0.42, 0.58), "yogun": (0.22, 0.36)}
# insansız karelerin sis düzeyi, ilk test kümesindeki düzeyle aynı; listede olmayanlar temiz
EMPTY_LEVEL = {"insansiz-2": "hafif", "insansiz-3": "yogun", "insansiz-4": "hafif", "insansiz-5": "orta",
               "insansiz-6": "orta", "insansiz-8": "yogun"}


def level_of(name):
    kind = name.rsplit("-", 1)[0]
    return EMPTY_LEVEL.get(name, "temiz") if kind == "insansiz" else kind


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for arg in ("--test", "--clean", "--out"):
        ap.add_argument(arg, required=True)
    a = ap.parse_args()
    if os.path.exists(a.out):
        sys.exit("Çıktı klasörü zaten var: " + a.out)
    os.makedirs(os.path.join(a.out, "goruntuler"))
    shutil.copytree(os.path.join(a.test, "etiketler"), os.path.join(a.out, "etiketler"))
    shutil.copy(os.path.join(a.test, "siniflar.txt"), a.out)

    def one(job):
        index, src = job
        name = os.path.splitext(os.path.basename(src))[0]
        level = level_of(name)
        dst = os.path.join(a.out, "goruntuler", name + ".jpg")
        if level == "temiz":
            shutil.copy(src, dst)
            return dict(dosya=name, sis=level)
        rng = np.random.default_rng([SEED, index])
        clean = cv2.imdecode(np.fromfile(os.path.join(a.clean, name + ".png"), np.uint8), cv2.IMREAD_COLOR)
        img, params = add_varied_haze(clean, rng, float(rng.uniform(*T_MEAN[level])))
        cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tofile(dst)
        return dict(dosya=name, sis=level, **params)

    with ThreadPoolExecutor(4) as pool:
        rows = list(pool.map(one, enumerate(sorted(glob.glob(os.path.join(a.test, "goruntuler", "*.jpg"))))))
    with open(os.path.join(a.out, "sis.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, max(rows, key=len).keys())
        w.writeheader()
        w.writerows(rows)
    print("%d görüntü, %d sisli" % (len(rows), sum(len(r) > 2 for r in rows)))


if __name__ == "__main__":
    main()
