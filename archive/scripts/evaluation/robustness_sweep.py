"""Dayanıklılık taraması: eşikler bozulma şiddetine göre ne kadar dayanıklı?

Kullanım:
  python scripts/evaluation/robustness_sweep.py --data <dataset> --thresholds scripts/evaluation/thresholds.json \
      --out scripts/evaluation/robustness.csv

tune_thresholds.py eşikleri RASTGELE şiddetli bozulmalarla (t = 0,3-0,8, gama 2-4) seçti.
Burada aynı eşikleri SABİT şiddetlerle deneriz: her seviyede 242 temiz doğrulama karosunun
kaçı doğru sınıflanıyor? Eğitim aralığının dışındaki seviyeler (çok hafif sis, hafif
karartma, çok güçlü karartma) de dahil edilir; eşik oralarda nerede kırılıyor görülür.
"""
import argparse
import csv
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', 'scripts')))  # scripts/ kökü

from data.prepare_dataset import read_image  # noqa: E402
from evaluation.tune_thresholds import classify  # noqa: E402
from imgproc.analyze import analyze  # noqa: E402
from imgproc.degrade import add_haze, add_low_light  # noqa: E402

SEED = 0
HAZE_A = 0.9  # atmosfer ışığı sabit tutulur, yalnızca iletim t değişir (t küçük = yoğun sis)
# (seviye, eğitim aralığında mı?) Eğitim aralığı: t 0,3-0,8 ve gama 2-4.
HAZE_T = [0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2]
GAMMAS = [1.2, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0]


def predict(imgs, thr):
    """Her kare için sınıf numarası (0 net, 1 sis, 2 karanlık)."""
    feats = np.array([(analyze(i)["dark"], analyze(i)["low"]) for i in imgs])
    return classify(feats[:, 0], feats[:, 1], thr["t_haze"], thr["t_black"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=os.path.join(os.environ.get("PROJECT_ROOT", "."), "dataset"))
    ap.add_argument("--thresholds", default="scripts/evaluation/thresholds.json")
    ap.add_argument("--out", default="robustness.csv")
    args = ap.parse_args()

    with open(args.thresholds, encoding="utf-8") as f:
        thr = json.load(f)["thresholds"]
    with open(os.path.join(args.data, "manifest.csv"), encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["bolme"] == "val" and r["kosul"] == "temiz"]
    clean = [read_image(os.path.join(args.data, "images", "val", r["dosya"] + ".jpg")) for r in rows]
    rng = np.random.default_rng(SEED)
    print("eşikler:", thr, "| karo sayısı:", len(clean))

    results = []  # (tür, seviye, eğitim aralığında mı, doğru oran)

    # Net kareler: doğru cevap "net" (0). Hatalı alarm oranı bununla görülür.
    p = predict(clean, thr)
    results.append(("net", "-", "-", float(np.mean(p == 0))))

    for t in HAZE_T:
        p = predict([add_haze(i, rng, t=t, a=HAZE_A)[0] for i in clean], thr)
        results.append(("sis", "t=%.1f" % t, "evet" if 0.3 <= t <= 0.8 else "hayır", float(np.mean(p == 1))))
    for g in GAMMAS:
        p = predict([add_low_light(i, rng, gamma=g)[0] for i in clean], thr)
        results.append(("karanlik", "gama=%.1f" % g, "evet" if 2.0 <= g <= 4.0 else "hayır", float(np.mean(p == 2))))

    print("\n%-9s %-10s %-18s %s" % ("tür", "seviye", "eğitim aralığında", "doğru sınıflanan"))
    for kind, level, inside, acc in results:
        print("%-9s %-10s %-18s %.3f" % (kind, level, inside, acc))

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["tur", "seviye", "egitim_araliginda", "dogru_oran"])
        w.writerows([(k, l, i, "%.4f" % a) for k, l, i, a in results])
    print("\nYazıldı:", args.out)


if __name__ == "__main__":
    main()
