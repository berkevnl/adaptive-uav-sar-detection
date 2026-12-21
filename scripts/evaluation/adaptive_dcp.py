"""Sis yoğunluğuna göre uyarlanan Fast DCP deneyi: ham, sabit DCP ve uyarlanan DCP'nin karşılaştırması.

Fikir: DCP'nin `omega` parametresi (sisin ne kadarının kaldırılacağı) kareye sabit verilmez; karenin ölçülen sis
düzeyine (hafif / orta / yoğun, bkz. imgproc.analyze.fog_level) göre seçilir. Hafif sisi güçlü gidermek gürültüyü
ve renk bozulmasını artırabilir; yoğun sis için zayıf giderme yetersiz kalabilir.

Protokol (sonuçlar görülmeden yazıldı):
  1. Eşleme yalnızca DOĞRULAMA karolarında seçilir: her sis düzeyi için {ham} ∪ {omega ızgarası} arasından en yüksek
     mAP50'yi veren. Test kümesi bu aşamada kullanılmaz.
  2. Seçilen eşleme TEST kümesinde bir kez ölçülür: ham, sabit DCP (omega 0,85) ve uyarlanan DCP.
  3. Kabul kuralı: uyarlanan DCP, hamı sisli test görüntülerinde mAP50'de en az +0,03 geçmeli ve eşli bootstrap
     aralığı 0'ı dışarıda bırakmalı. Aksi halde varsayılan olarak ham kalır.

Kullanım (proje kökünden):
  python scripts/evaluation/adaptive_dcp.py --weights <ağırlık.pt> --val <yeni_dataset> --test <test-seti> --out <klasör>
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # scripts/ kökü
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import compare_models as cm  # noqa: E402
from imgproc.analyze import analyze, fog_level  # noqa: E402
from imgproc.enhance import fast_dcp  # noqa: E402
from imgproc.select_enhancement import HAZE, THRESHOLDS, classify_frame  # noqa: E402

OMEGAS = (0.5, 0.65, 0.8, 0.9, 0.95)
FIXED_OMEGA = 0.85          # projenin şimdiki sabit değeri
LEVELS = ("hafif", "orta", "yoğun")


def level_of(img):
    feats = analyze(img)
    return fog_level(feats["dark"]) if classify_frame(feats, THRESHOLDS) == HAZE else None


def detect(detector, img, omega):
    """Dilimleme + karo başına DCP (omega None ise ham) + NMS. cm.detect_frame ile aynı yerleşim."""
    H, W = img.shape[:2]
    tiles, offs = [], []
    for y in cm.tile_starts(H):
        for x in cm.tile_starts(W):
            t = img[y:y + cm.TILE, x:x + cm.TILE]
            tiles.append(t if omega is None else fast_dcp(t, omega=omega))
            offs.append((x, y))
    boxes, scores = [], []
    for i in range(0, len(tiles), 16):
        for (x, y), (b, s) in zip(offs[i:i + 16], detector(tiles[i:i + 16])):
            if len(b):
                boxes.append(b + np.array([x, y, x, y], np.float32))
                scores.append(s)
    if not boxes:
        return np.zeros((0, 4), np.float32), np.zeros(0, np.float32)
    return cm.nms_keep(np.concatenate(boxes), np.concatenate(scores), cm.NMS_IOU)


def frame_record(detector, img, gt, omega):
    b, s = detect(detector, img, omega)
    return dict(n_gt=len(gt), scores=s.tolist(), tp=cm.match_frame(b, s, gt).tolist())


def paired_diff(a, b, key="mAP50", n=1000, seed=42):
    """İki yöntemin (aynı karelerde) fark aralığı: kareler birlikte yeniden örneklenir."""
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(n):
        idx = rng.integers(0, len(a), len(a))
        d.append(cm.metrics([a[i] for i in idx])[key] - cm.metrics([b[i] for i in idx])[key])
    return np.percentile(d, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    detector = cm.UltraDetector(a.weights, a.device)
    t0 = time.time()

    # ---- 1) doğrulamada eşleme seçimi
    val = {lv: [] for lv in LEVELS}
    for groups, img_path, lab_path in cm.load_set("val", a.val):
        if "sisli" not in groups:
            continue
        img = cm.read_image(img_path)
        lv = level_of(img)
        if lv:
            val[lv].append((img, cm.read_labels(lab_path, img.shape[1], img.shape[0])))
    table, mapping = {}, {}
    for lv in LEVELS:
        row = {}
        for om in (None,) + OMEGAS:
            row[om] = cm.metrics([frame_record(detector, im, gt, om) for im, gt in val[lv]])
        table[lv] = row
        best = max(row, key=lambda k: row[k]["mAP50"])
        mapping[lv] = best
        print("doğrulama %-6s n=%-3d ham %.3f | %s | seçilen: %s" % (
            lv, len(val[lv]), row[None]["mAP50"],
            " ".join("%.2f:%.3f" % (o, row[o]["mAP50"]) for o in OMEGAS), "ham" if best is None else best))

    # ---- 2) testte tek ölçüm
    variants = {"ham": [], "sabit": [], "uyarlanan": []}
    levels = []
    for groups, img_path, lab_path in cm.load_set("test", a.test):
        img = cm.read_image(img_path)
        gt = cm.read_labels(lab_path, img.shape[1], img.shape[0])
        lv = level_of(img)
        levels.append(lv)
        raw = frame_record(detector, img, gt, None)
        variants["ham"].append(raw)
        if lv is None:                       # net bulunan kareye hiçbir şey uygulanmaz
            variants["sabit"].append(raw)
            variants["uyarlanan"].append(raw)
            continue
        variants["sabit"].append(frame_record(detector, img, gt, FIXED_OMEGA))
        om = mapping[lv]
        variants["uyarlanan"].append(raw if om is None else frame_record(detector, img, gt, om))

    foggy = [i for i, lv in enumerate(levels) if lv]
    lines = ["# Uyarlanan DCP deneyi", "",
             "Ağırlık: `%s`. Süre: %.0f sn." % (os.path.basename(a.weights), time.time() - t0), "",
             "## 1. Doğrulamada seçilen omega (sisli karolar, mAP50)", "",
             "| Sis düzeyi | Karo | Ham | " + " | ".join("%.2f" % o for o in OMEGAS) + " | Seçilen |",
             "|---|---|---|" + "---|" * len(OMEGAS) + "---|"]
    for lv in LEVELS:
        r = table[lv]
        lines.append("| %s | %d | %.3f | %s | %s |" % (lv, len(val[lv]), r[None]["mAP50"],
                     " | ".join("%.3f" % r[o]["mAP50"] for o in OMEGAS), "ham" if mapping[lv] is None else "%.2f" % mapping[lv]))
    lines += ["", "## 2. Test kümesi", "",
              "Ölçülen sis düzeyi: " + ", ".join("%s %d" % (lv, levels.count(lv)) for lv in LEVELS) +
              ", net %d (net kareye giderme uygulanmaz)." % levels.count(None), "",
              "| Yöntem | Küme | mAP50 | Recall | Precision | F1 | Yanlış alarm/görüntü |", "|---|---|---|---|---|---|---|"]
    for name, fr in variants.items():
        for title, idx in (("tüm 50", range(len(fr))), ("sisli %d" % len(foggy), foggy)):
            m = cm.metrics([fr[i] for i in idx])
            lines.append("| %s | %s | %.3f | %.3f | %.3f | %.3f | %.2f |" % (
                name, title, m["mAP50"], m["recall"], m["precision"], m["f1"], m["fp_per_frame"]))
    lines += ["", "Fark (eşli bootstrap, sisli görüntüler, mAP50, %95 aralık):", ""]
    verdict = {}
    for name in ("sabit", "uyarlanan"):
        x = [variants[name][i] for i in foggy]
        y = [variants["ham"][i] for i in foggy]
        d = cm.metrics(x)["mAP50"] - cm.metrics(y)["mAP50"]
        lo, hi = paired_diff(x, y)
        verdict[name] = d >= 0.03 and lo > 0
        lines.append("- %s − ham: %+.3f [%+.3f, %+.3f]" % (name, d, lo, hi))
    lines += ["", "Kabul kuralı (≥ +0,03 ve aralık 0'ın üstünde): uyarlanan **%s**." % (
        "KABUL" if verdict["uyarlanan"] else "KABUL EDİLMEDİ, ham kalır")]
    os.makedirs(a.out, exist_ok=True)
    open(os.path.join(a.out, "adaptive_dcp.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    json.dump({lv: (None if mapping[lv] is None else mapping[lv]) for lv in LEVELS},
              open(os.path.join(a.out, "adaptive_dcp_mapping.json"), "w"))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
