"""Sis eşiğini doğrulama setinde ızgara aramayla seçer.

Kullanım:
  python scripts/evaluation/tune_thresholds.py --data <yeni_dataset> --out scripts/evaluation/thresholds.json

Fikir:
  1. Doğrulama setindeki TEMİZ karolar alınır. Her birinden iki sürüm üretilir:
     net (olduğu gibi) ve sis (add_haze). Böylece her karenin doğru etiketi bilinir.
     Veri setindeki "sis_iyi" karolar sis giderilmiş halde kayıtlıdır; analiz giderme ÖNCESİ
     kareyi görmesi gerektiği için onlar kullanılmaz.
  2. Her sürüm için analyze() ile `dark` ölçütü alınır.
  3. `t_haze` eşiği ızgarada aranır; iki sınıfın ortalama doğruluğunu (dengeli doğruluk) en yükselten seçilir.
  4. Dürüst ölçüm için kaynak görüntüler ikiye bölünür. Eşik yarısında aranır, diğer yarısında test edilir.
     Son eşik tüm veriyle yeniden aranır.
"""
import argparse
import csv
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # scripts/ kökü

from data.prepare_dataset import read_image  # noqa: E402
from imgproc.analyze import analyze  # noqa: E402
from imgproc.degrade import add_haze  # noqa: E402

CLASSES = ("net", "sis")  # etiket sırası (karışıklık matrisinde de bu sıra)
SEED = 0
GRID = np.arange(0.05, 0.61, 0.01)  # dark >= t_haze -> sis


def classify(dark, t_haze):
    """Kural (select_enhancement.py ile aynı olmalı). Dizilerle çalışır: 0 = net, 1 = sis."""
    return (np.asarray(dark) >= t_haze).astype(int)


def load_samples(data):
    """Temiz doğrulama karolarından (dark, etiket, kaynak görüntü adı) üretir."""
    rng = np.random.default_rng(SEED)
    dark, labels, source = [], [], []
    with open(os.path.join(data, "manifest.csv"), encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["bolme"] == "val" and r["kosul"] == "temiz"]
    for r in rows:
        img = read_image(os.path.join(data, "images", "val", r["dosya"] + ".jpg"))
        for label, v in enumerate((img, add_haze(img, rng)[0])):  # net, sis
            dark.append(analyze(v)["dark"])
            labels.append(label)
            source.append(r["orijinal"])
    return np.array(dark), np.array(labels), np.array(source)


def balanced_accuracy(pred, true):
    """İki sınıfın doğruluklarının ortalaması."""
    return float(np.mean([np.mean(pred[true == c] == c) for c in range(2)]))


def grid_search(dark, labels):
    """Tüm eşikleri dener, en iyisini döndürür."""
    best = (-1.0, None)
    for t in GRID:
        acc = balanced_accuracy(classify(dark, t), labels)
        if acc > best[0]:
            best = (acc, dict(t_haze=round(float(t), 3)))
    return best


def print_confusion(pred, labels):
    m = np.zeros((2, 2), dtype=int)
    for t, p in zip(labels, pred):
        m[t, p] += 1
    print("gerçek \\ tahmin  " + "  ".join(c.rjust(6) for c in CLASSES))
    for name, row in zip(CLASSES, m):
        print(name.ljust(16) + "  ".join(str(v).rjust(6) for v in row))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="thresholds.json")
    args = ap.parse_args()

    dark, labels, source = load_samples(args.data)
    print("örnek sayısı: %d (net/sis eşit), kaynak görüntü: %d" % (len(labels), len(set(source))))

    names = sorted(set(source))
    tune_names = set(names[0::2])
    in_tune = np.array([s in tune_names for s in source])

    acc_tune, thr_half = grid_search(dark[in_tune], labels[in_tune])
    acc_test = balanced_accuracy(classify(dark[~in_tune], **thr_half), labels[~in_tune])
    print("\nYarı A'da aranan eşik:", thr_half)
    print("  doğruluk (arama yarısı): %.3f, (görülmemiş yarı): %.3f" % (acc_tune, acc_test))

    acc_all, thr = grid_search(dark, labels)
    print("\nSon eşik (tüm veri):", thr)
    print("  doğruluk: %.3f" % acc_all)
    print_confusion(classify(dark, **thr), labels)

    out = {"thresholds": thr, "balanced_accuracy_all": round(acc_all, 4),
           "balanced_accuracy_unseen_half": round(acc_test, 4), "samples": int(len(labels))}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("\nYazıldı:", args.out)


if __name__ == "__main__":
    main()
