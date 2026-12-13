"""Temiz veri seti tamamlama: karma veri setindeki temiz karolara ek olarak, karma veri setinde
hiç kullanılmamış orijinal SARD ve HERIDAL kareleriyle bozulmasız karolar üretir.

Hedef: karma veri setiyle aynı kaynak ve bölme sayıları (SARD train 1500, HERIDAL train 1250,
SARD val 300, HERIDAL val 250). Mevcut temiz karolar olduğu gibi korunur, eksik kısım eklenir.
Kurallar:
  - Kare seçimi: karma veri setinde orijinal adı geçmeyen kareler (benzersizlik).
  - Bölme: SARD doğrulama blokları ve HERIDAL doğrulama konum kodları prepare_dataset ile aynıdır.
  - Bozulma kontrolü: karo, analiz kuralından NET çıkmalı (karanlık ya da sisli karo alınmaz).
  - Etiket: pozitif karo kutuları YOLO formatında, negatif karo boş .txt dosyasıdır.
  - Oran: karma veri setindeki gibi yaklaşık %90 insanlı, %10 insansız karo.

Kullanım (proje kökünden):
  python scripts/data/build_clean_dataset.py --heridal <voc_dir> --sard <sard_dir> \
      --karma <karma_dataset_dir> --out <temiz_dataset_dir>
Çıkış klasörü mevcut olabilir (temiz kopyalar yerinde kalır); manifest.csv varsa betik durur.
"""
import argparse
import collections
import csv
import os
import shutil
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MAIN = os.path.normpath(os.path.join(HERE, '..', '..', '..', 'scripts'))  # ana betikler
sys.path.insert(0, HERE)                              # bu klasör (arşiv)
sys.path.insert(0, os.path.join(MAIN, 'data'))        # prepare_dataset
sys.path.insert(0, MAIN)                              # imgproc

import prepare_dataset as P  # noqa: E402
from imgproc.analyze import analyze  # noqa: E402
from imgproc.select_enhancement import NET, classify_frame  # noqa: E402

TRIES = 3          # bir kare için denenen karo konumu sayısı
MANIFEST_FIELDS = ["dosya", "bolme", "kaynak", "orijinal", "grup", "x", "y", "kosul",
                   "kutu", "t", "A", "gamma", "photons", "sigma"]


def need_counts(src, split):
    """Karma veri setinin bu kaynak+bölme için toplam karo sayısı ve pozitif/negatif dağılımı."""
    total = sum(P.PLAN[(src, split)])
    n_pos = int(round(total * P.POSITIVE_RATIO))
    return total, n_pos, total - n_pos


def clean_rows(karma_rows):
    return [r for r in karma_rows if r["kosul"] == "temiz"]


def existing_max_index(rows):
    """Her (kaynak, bölme) için temiz dosya adlarındaki en büyük sıra numarası."""
    mx = collections.Counter()
    for r in rows:
        key = (r["kaynak"], r["bolme"])
        mx[key] = max(mx[key], int(r["dosya"].rsplit("_", 1)[1]))
    return mx


def load_for_source(item):
    img = P.read_image(item["path"])
    if item["scale"] != 1.0:
        img = cv2.resize(img, item["size"], interpolation=cv2.INTER_AREA)
    return img


def pick_items(items, src, split, n_pos, n_neg, log):
    """Sırayla kullanılmamış kareleri dener; her kare en fazla bir karo verir."""
    rng = P.rng_for("clean", src, split)
    order = rng.permutation(len(items))
    got = {"pos": [], "neg": []}
    quota = {"pos": n_pos, "neg": n_neg}
    rejected = 0
    for i in order:
        if len(got["pos"]) >= n_pos and len(got["neg"]) >= n_neg:
            break
        item = items[i]
        has_boxes = bool(item["boxes"])
        if has_boxes and len(got["pos"]) < quota["pos"]:
            kind = "pos"
        elif len(got["neg"]) < quota["neg"]:
            kind = "neg"       # boş kareler yalnızca negatif karo verir
        else:
            rejected += 1
            continue
        img = load_for_source(item)
        found = None
        for t in range(TRIES):
            r = P.rng_for("clean", src, split, item["name"], kind, t)
            pos = P.positive_tile(item, r) if kind == "pos" else P.negative_tile(item, r)
            if not pos:
                continue
            x, y = pos
            tile = img[y:y + P.TILE, x:x + P.TILE]
            if classify_frame(analyze(tile)) == NET:
                found = (pos, tile)
                break
        if found:
            got[kind].append((item, found[0], found[1]))
        else:
            rejected += 1
    log("  %s %s: aday %d, alınan pozitif %d/%d, negatif %d/%d, reddedilen kare %d" % (
        src, split, len(items), len(got["pos"]), n_pos, len(got["neg"]), n_neg, rejected))
    if len(got["pos"]) < n_pos or len(got["neg"]) < n_neg:
        raise RuntimeError("%s %s: yeterli temiz kare yok" % (src, split))
    return got["pos"] + got["neg"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for arg in ("--heridal", "--sard", "--karma", "--out"):
        ap.add_argument(arg, required=True)
    args = ap.parse_args()
    log = print

    if os.path.exists(os.path.join(args.out, "manifest.csv")):
        sys.exit("manifest.csv zaten var, betik iki kez çalıştırılmaz: " + args.out)

    karma_rows = list(csv.DictReader(open(os.path.join(args.karma, "manifest.csv"), encoding="utf-8")))
    used = {r["orijinal"] for r in karma_rows}
    base_clean = clean_rows(karma_rows)
    max_idx = existing_max_index(base_clean)

    heridal = P.load_heridal(args.heridal)
    sard = P.load_sard(args.sard)
    val_codes = P.choose_heridal_val(heridal)
    log("HERIDAL doğrulama konum kodları: %s" % sorted(val_codes))

    def free(items):
        return [it for it in items if os.path.basename(it["path"]) not in used]

    pools = {
        ("sard", "train"): free([it for it in sard if it["group"] == "train_blok"]),
        ("sard", "val"): free([it for it in sard if it["group"] == "val_blok"]),
        ("her", "train"): free([it for it in heridal if it["group"] not in val_codes]),
        ("her", "val"): free([it for it in heridal if it["group"] in val_codes]),
    }
    new_tiles = []  # (src, split, item, pos, tile)
    for src in ("sard", "her"):
        for split in ("train", "val"):
            total, n_pos, n_neg = need_counts(src, split)
            have = sum(1 for r in base_clean if (r["kaynak"], r["bolme"]) == (src, split))
            need = total - have
            if need <= 0:
                log("%s %s: zaten tam (%d)" % (src, split, have))
                continue
            # yeni karoların pozitif/negatif oranı, toplam hedefin oranına göre
            new_pos = int(round(need * P.POSITIVE_RATIO))
            new_neg = need - new_pos
            log("%s %s: hedef %d, temiz mevcut %d, eklenecek %d (pozitif %d, negatif %d)" % (
                src, split, total, have, need, new_pos, new_neg))
            for item, pos, tile in pick_items(pools[(src, split)], src, split, new_pos, new_neg, log):
                new_tiles.append((src, split, item, pos, tile))

    # Adlandırma ve yazma
    os.makedirs(os.path.join(args.out, "images", "train"), exist_ok=True)
    os.makedirs(os.path.join(args.out, "images", "val"), exist_ok=True)
    os.makedirs(os.path.join(args.out, "labels", "train"), exist_ok=True)
    os.makedirs(os.path.join(args.out, "labels", "val"), exist_ok=True)

    # Mevcut temiz karoları (karma veri setinden) bu klasöre kopyala (yoksa)
    for r in base_clean:
        for kind, ext in (("images", ".jpg"), ("labels", ".txt")):
            dst = os.path.join(args.out, kind, r["bolme"], r["dosya"] + ext)
            if not os.path.exists(dst):
                shutil.copy2(os.path.join(args.karma, kind, r["bolme"], r["dosya"] + ext), dst)

    rows = []
    counter = collections.Counter(max_idx)
    for src, split, item, pos, tile in sorted(new_tiles, key=lambda t: (t[0], t[1], t[2]["name"], t[3])):
        counter[(src, split)] += 1
        kind = "insanli" if P.yolo_lines(item, pos) else "insansiz"
        stem = "%s_%s_temiz_%s_%04d" % (P.SOURCE_NAMES[src], split, kind, counter[(src, split)])
        lines = P.yolo_lines(item, pos)
        P.write_image(os.path.join(args.out, "images", split, stem + ".jpg"), tile)
        with open(os.path.join(args.out, "labels", split, stem + ".txt"), "w") as f:
            f.write("".join(l + "\n" for l in lines))
        rows.append({"dosya": stem, "bolme": split, "kaynak": src, "orijinal": os.path.basename(item["path"]),
                     "grup": item["group"], "x": pos[0], "y": pos[1], "kosul": "temiz", "kutu": len(lines)})

    all_rows = base_clean + rows
    with open(os.path.join(args.out, "manifest.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, MANIFEST_FIELDS)
        w.writeheader()
        for r in all_rows:
            w.writerow({k: r.get(k, "") for k in MANIFEST_FIELDS})
    shutil.copy2(os.path.join(args.karma, "data.yaml"), os.path.join(args.out, "data.yaml"))
    verify(all_rows, args.out)


def verify(rows, out):
    for split in ("train", "val"):
        imgs = {os.path.splitext(f)[0] for f in os.listdir(os.path.join(out, "images", split))}
        lbls = {os.path.splitext(f)[0] for f in os.listdir(os.path.join(out, "labels", split))}
        names = {r["dosya"] for r in rows if r["bolme"] == split}
        assert imgs == lbls == names, "görüntü/etiket uyuşmuyor: " + split
    for split in ("train", "val"):
        tr = {(r["kaynak"], r["orijinal"]) for r in rows if r["bolme"] == "train"}
        va = {(r["kaynak"], r["orijinal"]) for r in rows if r["bolme"] == "val"}
        assert not tr & va, "bölmeler arasında aynı orijinal kare var"
    for src in ("sard", "her"):
        for split in ("train", "val"):
            sub = [r for r in rows if r["kaynak"] == src and r["bolme"] == split]
            total, n_pos, _ = need_counts(src, split)
            pos = sum(r["kutu"] > 0 for r in sub)
            assert len(sub) == total, (src, split, len(sub), total)
            print("%-4s %-5s toplam=%d insanli=%d insansiz=%d" % (src, split, len(sub), pos, len(sub) - pos))
    print("TEMİZ VERİ SETİ DOĞRULANDI: toplam train=%d, val=%d" % (
        sum(r["bolme"] == "train" for r in rows), sum(r["bolme"] == "val" for r in rows)))


if __name__ == "__main__":
    main()
