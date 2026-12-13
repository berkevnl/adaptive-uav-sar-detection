"""Temiz veri setine WiSARD görüntüleri ekler (bozulmasız karolar).

Kaynak: WiSARD train (görünür bant, YOLO etiketleri, tek sınıf). Kurallar:
  - Bölme sekans bazında: doğrulama sekansları VAL_SEQ'te, geri kalanı eğitim. Aynı sekansın
    kareleri iki bölmeye düşmez (ardışık video kareleri çok benzer).
  - Seyrekleştirme: her sekansta her STRIDE. kare alınır (ardışık kareler tekrar etmesin).
  - Her kare en fazla bir karo verir; karo bozulma analizinden NET çıkmalı (build_clean_dataset ile aynı).
  - Etiket: pozitif karo YOLO kutuları, negatif karo boş .txt.
  - Hedef toplamlar (eğitim/doğrulama) temiz veri setinin mevcut temiz karolarına eklenir.

Kullanım (proje kökünden):
  python scripts/data/add_wisard_clean.py --wisard <WiSARDv1/train> --karma <karma_dataset> \
      --out <temiz_dataset> [--train-target 2000] [--val-target 400] [--stride 5]
"""
import argparse
import csv
import glob
import os
import re
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
MAIN = os.path.normpath(os.path.join(HERE, '..', '..', '..', 'scripts'))  # ana betikler
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(MAIN, 'data'))  # prepare_dataset
sys.path.insert(0, MAIN)

import cv2  # noqa: E402

import build_clean_dataset as B  # noqa: E402
import prepare_dataset as P  # noqa: E402

VAL_SEQ = ("200528_Everson_Mavic_Mini_VIS_0028", "210417_MtErie_Enterprise_VIS_0003", "200717_Mission_FLIR_VIS")
POS_RATIO = P.POSITIVE_RATIO
MANIFEST_FIELDS = B.MANIFEST_FIELDS


def sequence_of(name):
    """Kareyi sekansına bağlar (sondaki kare numarası atılır). DJI videoları tek sekans sayılır."""
    stem = os.path.splitext(name)[0]
    if stem.startswith("DJI"):
        return "DJI"
    return re.sub(r"_\d+$", "", stem)


def frame_number(name):
    m = re.search(r"(\d+)$", os.path.splitext(name)[0])
    return int(m.group(1)) if m and not name.startswith("DJI") else 0


def load_wisard(root):
    items = []
    for img in glob.glob(os.path.join(root, "images", "*")):
        base = os.path.basename(img)
        stem = os.path.splitext(base)[0]
        lab = os.path.join(root, "labels", stem + ".txt")
        if not os.path.exists(lab):
            continue
        im = cv2.imread(img)
        H, W = im.shape[:2]
        boxes = []
        for line in open(lab, encoding="utf-8"):
            p = line.split()
            if len(p) == 5:
                _, xc, yc, w, h = map(float, p)
                boxes.append([(xc - w / 2) * W, (yc - h / 2) * H, (xc + w / 2) * W, (yc + h / 2) * H])
        items.append({"name": stem, "path": img, "boxes": boxes, "group": sequence_of(base),
                      "frame": frame_number(base), "size": (W, H), "scale": 1.0})
    return items


def sample(items, stride):
    """Her sekansta, kare numarasına göre sıralı, her `stride`inci kare."""
    seqs = {}
    for it in items:
        seqs.setdefault(it["group"], []).append(it)
    out = []
    for g, lst in seqs.items():
        lst.sort(key=lambda it: (it["frame"], it["name"]))
        out += lst[::stride]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for arg in ("--wisard", "--karma", "--out"):
        ap.add_argument(arg, required=True)
    ap.add_argument("--train-target", type=int, default=2000)
    ap.add_argument("--val-target", type=int, default=400)
    ap.add_argument("--stride", type=int, default=5, help="eğitim sekansları için kare aralığı")
    ap.add_argument("--val-stride", type=int, default=2, help="doğrulama sekansları için kare aralığı")
    args = ap.parse_args()
    log = print

    karma_rows = list(csv.DictReader(open(os.path.join(args.karma, "manifest.csv"), encoding="utf-8")))
    base = [r for r in karma_rows if r["kosul"] == "temiz"]
    have = {s: sum(1 for r in base if r["bolme"] == s) for s in ("train", "val")}
    need = {"train": args.train_target - have["train"], "val": args.val_target - have["val"]}
    log("Mevcut temiz: %s, eklenecek: %s" % (have, need))

    every = load_wisard(args.wisard)
    val_items = sample([it for it in every if it["group"] in VAL_SEQ], args.val_stride)
    train_items = sample([it for it in every if it["group"] not in VAL_SEQ], args.stride)
    log("Örneklenen kare: eğitim adayı %d, doğrulama adayı %d" % (len(train_items), len(val_items)))

    new = []
    for split, pool in (("train", train_items), ("val", val_items)):
        n_pos = int(round(need[split] * POS_RATIO))
        n_neg = need[split] - n_pos
        for item, pos, tile in B.pick_items(pool, "wsd", split, n_pos, n_neg, log):
            new.append((split, item, pos, tile))

    for sub in ("images", "labels"):
        for split in ("train", "val"):
            os.makedirs(os.path.join(args.out, sub, split), exist_ok=True)
    # Karma'daki temiz karolar temiz veri setinde yoksa kopyala (önceki adımda zaten kopyalanmış olabilir)
    for r in base:
        for kind, ext in (("images", ".jpg"), ("labels", ".txt")):
            dst = os.path.join(args.out, kind, r["bolme"], r["dosya"] + ext)
            if not os.path.exists(dst):
                shutil.copy2(os.path.join(args.karma, kind, r["bolme"], r["dosya"] + ext), dst)

    rows = []
    counter = {"train": 0, "val": 0}
    for split, item, pos, tile in sorted(new, key=lambda t: (t[0], t[1]["name"], t[2])):
        lines = P.yolo_lines(item, pos)
        counter[split] += 1
        kind = "insanli" if lines else "insansiz"
        stem = "wisard_%s_temiz_%s_%04d" % (split, kind, counter[split])
        P.write_image(os.path.join(args.out, "images", split, stem + ".jpg"), tile)
        with open(os.path.join(args.out, "labels", split, stem + ".txt"), "w") as f:
            f.write("".join(l + "\n" for l in lines))
        rows.append({"dosya": stem, "bolme": split, "kaynak": "wisard", "orijinal": os.path.basename(item["path"]),
                     "grup": item["group"], "x": pos[0], "y": pos[1], "kosul": "temiz", "kutu": len(lines)})

    all_rows = base + rows
    with open(os.path.join(args.out, "manifest.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, MANIFEST_FIELDS)
        w.writeheader()
        for r in all_rows:
            w.writerow({k: r.get(k, "") for k in MANIFEST_FIELDS})
    verify(all_rows, args.out)


def verify(rows, out):
    for split in ("train", "val"):
        imgs = {os.path.splitext(f)[0] for f in os.listdir(os.path.join(out, "images", split))}
        lbls = {os.path.splitext(f)[0] for f in os.listdir(os.path.join(out, "labels", split))}
        names = {r["dosya"] for r in rows if r["bolme"] == split}
        assert imgs == lbls == names, "görüntü/etiket uyuşmuyor: " + split
    tr_seq = {r["grup"] for r in rows if r["kaynak"] == "wisard" and r["bolme"] == "train"}
    va_seq = {r["grup"] for r in rows if r["kaynak"] == "wisard" and r["bolme"] == "val"}
    assert not tr_seq & va_seq, "WiSARD sekansları bölmeler arasında ortak"
    tr = {(r["kaynak"], r["orijinal"]) for r in rows if r["bolme"] == "train"}
    va = {(r["kaynak"], r["orijinal"]) for r in rows if r["bolme"] == "val"}
    assert not tr & va, "bölmeler arasında aynı orijinal kare"
    for split in ("train", "val"):
        sub = [r for r in rows if r["bolme"] == split]
        pos = sum(int(r["kutu"]) > 0 for r in sub)
        print("%-5s toplam=%d insanli=%d insansiz=%d" % (split, len(sub), pos, len(sub) - pos))
    print("WiSARD eğitim sekansları:", sorted(tr_seq))
    print("WiSARD doğrulama sekansları:", sorted(va_seq))
    print("KONTROL TAMAM")


if __name__ == "__main__":
    main()
