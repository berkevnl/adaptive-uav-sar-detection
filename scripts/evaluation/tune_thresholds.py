"""Bozulma eşiklerini doğrulama setinde ızgara aramayla seçer.

Kullanım:
  python scripts/evaluation/tune_thresholds.py --data <dataset> --out scripts/evaluation/thresholds.json

Fikir:
  1. Doğrulama setindeki TEMİZ karolar alınır. Her birinden üç sürüm üretilir:
     net (olduğu gibi), sis (add_haze), karanlık (add_low_light).
     Böylece her karenin doğru etiketi bilinir.
     (Veri setindeki "_iyi" karolar zaten iyileştirilmiş halde kayıtlıdır; analiz
     iyileştirme ÖNCESİ kareyi görmesi gerektiği için onları kullanmıyoruz.)
  2. Her sürüm için analyze() ile (dark, low) kullanılır.
  3. İki eşik (t_haze, t_black) üzerinde ızgara aranır; üç sınıfın ortalama doğruluğunu (dengeli doğruluk)
     en yükselten eşikler seçilir.
  4. Dürüst ölçüm için: kaynak görüntüler ikiye bölünür. Eşikler yarısında aranır,
     diğer yarısında test edilir. Son eşikler tüm veriyle yeniden aranır.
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
from imgproc.degrade import add_haze, add_low_light  # noqa: E402

CLASSES = ("net", "sis", "karanlik")  # etiket sırası (karışıklık matrisinde de bu sıra)
SEED = 0

# Aranacak eşik değerleri (ızgara). Hepsi 0-1 aralığındaki ölçütler içindir.
GRID = {
    "t_haze": np.arange(0.05, 0.61, 0.01),    # dark >= t_haze -> sis
    "t_black": np.arange(0.005, 0.151, 0.005),  # low <= t_black -> karanlık
}


def classify(dark, low, t_haze, t_black):
    """Kural (select_enhancement.py ile aynı olmalı). Dizilerle çalışır, sınıf numarası döndürür.

    1) Karanlık kanal yüksekse sis.
    2) Değilse, en koyu pikseller siyaha yakınsa karanlık.
    3) Hiçbiri değilse net.
    """
    out = np.zeros(len(dark), dtype=int)                 # 0 = net
    haze = dark >= t_haze
    black = (~haze) & (low <= t_black)
    out[haze] = 1                                        # 1 = sis
    out[black] = 2                                       # 2 = karanlık
    return out


def load_samples(data):
    """Temiz doğrulama karolarından (ölçütler, etiket, kaynak görüntü adı) üretir."""
    rng = np.random.default_rng(SEED)
    feats, labels, source = [], [], []
    with open(os.path.join(data, "manifest.csv"), encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["bolme"] == "val" and r["kosul"] == "temiz"]
    for r in rows:
        img = read_image(os.path.join(data, "images", "val", r["dosya"] + ".jpg"))
        variants = (img, add_haze(img, rng)[0], add_low_light(img, rng)[0])  # net, sis, karanlık
        for label, v in enumerate(variants):
            a = analyze(v)
            feats.append((a["dark"], a["low"]))
            labels.append(label)
            source.append(r["orijinal"])
    return np.array(feats), np.array(labels), np.array(source)


def balanced_accuracy(pred, true):
    """Üç sınıfın doğruluklarının ortalaması (sınıf sayıları eşit olduğu için yalın ortalama da aynıdır)."""
    return float(np.mean([np.mean(pred[true == c] == c) for c in range(3)]))


def grid_search(feats, labels):
    """Tüm eşik ikililerini dener, en iyisini döndürür."""
    dark, low = feats.T
    best = (-1.0, None)
    for t_haze in GRID["t_haze"]:
        for t_black in GRID["t_black"]:
            acc = balanced_accuracy(classify(dark, low, t_haze, t_black), labels)
            if acc > best[0]:
                best = (acc, dict(t_haze=round(float(t_haze), 3), t_black=round(float(t_black), 3)))
    return best


def confusion(feats, labels, thr):
    """Satır = gerçek sınıf, sütun = tahmin."""
    pred = classify(*feats.T, **thr)
    m = np.zeros((3, 3), dtype=int)
    for t, p in zip(labels, pred):
        m[t, p] += 1
    return m


def print_confusion(m):
    print("gerçek \\ tahmin  " + "  ".join(c.rjust(8) for c in CLASSES))
    for name, row in zip(CLASSES, m):
        print(name.ljust(16) + "  ".join(str(v).rjust(8) for v in row))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=os.path.join(os.environ.get("PROJECT_ROOT", "."), "dataset"))
    ap.add_argument("--out", default="thresholds.json")
    args = ap.parse_args()

    feats, labels, source = load_samples(args.data)
    print("örnek sayısı: %d (net/sis/karanlık eşit), kaynak görüntü: %d" % (len(labels), len(set(source))))

    # Kaynak görüntüleri adlarına göre sıralayıp dönüşümlü iki yarıya ayır.
    names = sorted(set(source))
    tune_names = set(names[0::2])
    in_tune = np.array([s in tune_names for s in source])

    acc_tune, thr_half = grid_search(feats[in_tune], labels[in_tune])
    acc_test = balanced_accuracy(classify(*feats[~in_tune].T, **thr_half), labels[~in_tune])
    print("\nYarı A'da aranan eşikler:", thr_half)
    print("  doğruluk (arama yarısı): %.3f, (görülmemiş yarı): %.3f" % (acc_tune, acc_test))

    # Son eşikler: tüm veriyle.
    acc_all, thr = grid_search(feats, labels)
    print("\nSon eşikler (tüm veri):", thr)
    print("  doğruluk: %.3f (hedef >= 0,90)" % acc_all)
    print_confusion(confusion(feats, labels, thr))

    out = {"thresholds": thr, "balanced_accuracy_all": round(acc_all, 4),
           "balanced_accuracy_unseen_half": round(acc_test, 4), "samples": int(len(labels))}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("\nYazıldı:", args.out)


if __name__ == "__main__":
    main()
