"""Error analysis without training: missed people, false alarms, and condition effects.

Usage: python analyze_errors.py --data <dataset> --heridal <voc> --sard <sard>
          --work <temp_dir> --out <analysis_dir> --model name=best.pt [...]
The dataset and source directories are only read.
"""
import argparse
import collections
import csv
import os
import shutil
import sys

import cv2
import numpy as np
from ultralytics import YOLO

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # scripts/ root

from data import prepare_dataset as prep  # noqa: E402

CONF = 0.25
IOU = 0.5
SIZE_BINS = ((0, 24), (24, 32), (32, 48), (48, 64), (64, 96), (96, 10000))  # box side, pixels


def iou(a, b):
    w = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = w * h
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def ground_truth(data, row):
    """Ground-truth boxes of one tile in pixels (640x640)."""
    path = os.path.join(data, "labels", row["bolme"], row["dosya"] + ".txt")
    boxes = []
    with open(path) as f:
        for line in f:
            _, x, y, w, h = map(float, line.split())
            boxes.append([(x - w / 2) * 640, (y - h / 2) * 640,
                          (x + w / 2) * 640, (y + h / 2) * 640])
    return boxes


def predict(model, paths, imgsz):
    """Predictions at conf 0.05 (low threshold; the report filters them later)."""
    out = []
    for i in range(0, len(paths), 16):
        for r in model.predict(paths[i:i + 16], imgsz=imgsz, conf=0.05, verbose=False):
            out.append([(list(map(float, b)), float(c)) for b, c in
                        zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy())])
    return out


def match(gts, preds, conf):
    """Greedy one-to-one matching by score. Returns matched ground-truth indices and false-alarm types."""
    found, false = set(), []
    for box, score in sorted(preds, key=lambda p: -p[1]):
        if score < conf:
            continue
        overlaps = [iou(box, g) for g in gts]
        free = [(o, k) for k, o in enumerate(overlaps) if o >= IOU and k not in found]
        if free:
            found.add(max(free)[1])
        elif overlaps and max(overlaps) >= IOU:
            false.append("tekrar")       # duplicate of a matched box
        elif overlaps and max(overlaps) >= 0.1:
            false.append("kayik_kutu")   # loose box near a person
        else:
            false.append("arka_plan")    # background
    return found, false


def group_of(row):
    if row["kaynak"] == "her":
        return "heridal_" + row["grup"]
    frame = int(row["orijinal"].split("_")[0][3:])
    return "sard_kare_%s" % ("892-1129" if frame < 1130 else
                             "1130-1263" if frame < 1264 else "1264-1336")


def error_report(name, rows, gts, preds, lines):
    lines += ["", "## %s: kacan kisiler ve yanlis alarmlar (conf %.2f, IoU %.1f)" % (name, CONF, IOU)]
    keys = collections.OrderedDict((k, collections.Counter()) for k in ("boyut", "kosul", "grup"))
    false_all = collections.Counter()
    total = collections.Counter()
    for row, g, p in zip(rows, gts, preds):
        found, false = match(g, p, CONF)
        loose, _ = match(g, p, 0.05)
        for f in false:
            false_all[(row["kaynak"], f)] += 1
        if not g:
            total["insansiz_karo"] += 1
            total["insansiz_alarmli"] += bool(false)
        for i, b in enumerate(g):
            side = ((b[2] - b[0]) * (b[3] - b[1])) ** 0.5
            size = next("%d-%d" % s for s in SIZE_BINS if s[0] <= side < s[1])
            labels = (("boyut", "%s %s" % (row["kaynak"], size)),
                      ("kosul", "%s %s" % (row["kaynak"], row["kosul"])),
                      ("grup", group_of(row)))
            for kind, label in labels:
                keys[kind][(label, "n")] += 1
                keys[kind][(label, "tp")] += i in found
                keys[kind][(label, "loose")] += i in loose
            total["gt"] += 1
            total["tp"] += i in found
            total["loose"] += i in loose
    lines.append("Toplam recall %.3f (conf 0.05'te %.3f), %d kisi. Insansiz karolarda alarm: %d/%d" % (
        total["tp"] / total["gt"], total["loose"] / total["gt"], total["gt"],
        total["insansiz_alarmli"], total["insansiz_karo"]))
    for kind, counter in keys.items():
        lines += ["", "| %s | kisi | recall | recall (conf 0.05) |" % kind, "|---|---|---|---|"]
        labels = sorted({k[0] for k in counter},
                        key=lambda s: (s.split()[0], int(s.split()[-1].split("-")[0]))
                        if kind == "boyut" else (s, 0))
        for label in labels:
            n = counter[(label, "n")]
            lines.append("| %s | %d | %.3f | %.3f |" % (
                label, n, counter[(label, "tp")] / n, counter[(label, "loose")] / n))
    lines += ["", "| yanlis alarm | adet |", "|---|---|"]
    lines += ["| %s %s | %d |" % (k[0], k[1], v) for k, v in sorted(false_all.items())]


def write_set(root, name, items):
    """items: (file_stem, image, label_lines). Returns the YAML path of the validation set."""
    base = os.path.join(os.path.abspath(root), name).replace("\\", "/")
    for kind in ("images", "labels"):
        os.makedirs("%s/%s/val" % (base, kind), exist_ok=True)
    for stem, img, labels in items:
        prep.write_image("%s/images/val/%s.jpg" % (base, stem), img)
        with open("%s/labels/val/%s.txt" % (base, stem), "w") as f:
            f.write("".join(l + "\n" for l in labels))
    with open(base + "/set.yaml", "w") as f:
        f.write("path: %s\ntrain: images/val\nval: images/val\nnames:\n  0: human\n" % base)
    return base + "/set.yaml"


def score(model, yaml, work, imgsz=640):
    """Returns (precision, recall, mAP50, mAP50-95)."""
    m = model.val(data=yaml, imgsz=imgsz, batch=8, workers=0, plots=False, verbose=False,
                  project=os.path.abspath(work), name="val", exist_ok=True)
    return m.box.mp, m.box.mr, m.box.map50, m.box.map


def clean_crops(rows, args):
    """Yields each validation tile's clean pixels and its label lines (source image is re-read once per image)."""
    src = {("her", os.path.basename(i["path"])): i for i in prep.load_heridal(args.heridal)}
    src.update({("sard", os.path.basename(i["path"])): i for i in prep.load_sard(args.sard)})
    by_image = collections.defaultdict(list)
    for r in rows:
        by_image[(r["kaynak"], r["orijinal"])].append(r)
    for key, group in by_image.items():
        item = src[key]
        img = prep.read_image(item["path"])
        if item["scale"] != 1.0:
            img = cv2.resize(img, item["size"], interpolation=cv2.INTER_AREA)
        for r in group:
            x, y = int(r["x"]), int(r["y"])
            yield r, img[y:y + 640, x:x + 640].copy(), prep.yolo_lines(item, (x, y))


def miss_sheet(data, rows, gts, preds, path):
    """Contact sheet of up to 48 missed people (cropped and enlarged). Returns the total miss count."""
    misses = []
    for row, g, p in zip(rows, gts, preds):
        found, _ = match(g, p, CONF)
        misses += [(row, b) for i, b in enumerate(g) if i not in found]
    rng = np.random.default_rng(1)
    cells = []
    for k in rng.choice(len(misses), min(48, len(misses)), replace=False):
        row, b = misses[k]
        img = prep.read_image(os.path.join(data, "images", row["bolme"], row["dosya"] + ".jpg"))
        cx, cy = int((b[0] + b[2]) / 2), int((b[1] + b[3]) / 2)
        pad = cv2.copyMakeBorder(img, 80, 80, 80, 80, cv2.BORDER_CONSTANT)
        crop = cv2.resize(pad[cy:cy + 160, cx:cx + 160], (320, 320), interpolation=cv2.INTER_CUBIC)
        w, h = int(b[2] - b[0]), int(b[3] - b[1])
        cv2.rectangle(crop, (160 - w - 3, 160 - h - 3), (160 + w + 3, 160 + h + 3), (0, 0, 255), 1)
        cv2.putText(crop, "%s %s %dx%d" % (row["kaynak"], row["kosul"], w, h), (5, 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
        cells.append(crop)
    while len(cells) % 8:
        cells.append(np.zeros((320, 320, 3), np.uint8))
    prep.write_image(path, np.vstack([np.hstack(cells[i:i + 8]) for i in range(0, len(cells), 8)]))
    return len(misses)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for arg in ("--data", "--heridal", "--sard", "--work", "--out"):
        ap.add_argument(arg, required=True)
    ap.add_argument("--model", action="append", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    shutil.rmtree(args.work, ignore_errors=True)
    with open(os.path.join(args.data, "manifest.csv"), encoding="utf-8") as f:
        manifest = list(csv.DictReader(f))
    val = [r for r in manifest if r["bolme"] == "val"]
    models = [(s.split("=", 1)[0], YOLO(s.split("=", 1)[1])) for s in args.model]

    # Copies are used so that no cache is written into the dataset
    def copy_set(name, rows):
        items = []
        for r in rows:
            img = prep.read_image(os.path.join(args.data, "images", r["bolme"], r["dosya"] + ".jpg"))
            with open(os.path.join(args.data, "labels", r["bolme"], r["dosya"] + ".txt")) as f:
                items.append((r["dosya"], img, [l.strip() for l in f if l.strip()]))
        return write_set(args.work, name, items)

    lines = ["# Hata analizi"]
    gts = [ground_truth(args.data, r) for r in val]
    paths = [os.path.join(args.data, "images", "val", r["dosya"] + ".jpg") for r in val]

    # 1) Error report per model
    for name, model in models:
        preds = predict(model, paths, 640)
        error_report(name, val, gts, preds, lines)
        n = miss_sheet(args.data, val, gts, preds, os.path.join(args.out, "kacanlar_%s.jpg" % name))
        print(name, "missed people:", n, flush=True)

    # 2) The same images under the five conditions (paired comparison)
    variants = collections.defaultdict(list)
    for r, clean, labels in clean_crops(val, args):
        for cond in prep.CONDITIONS:
            # the same tile gets the same haze/dark parameters, raw or enhanced
            rng = prep.rng_for("paired", cond.split("_")[0], r["dosya"])
            img, _ = prep.apply_condition(clean.copy(), cond, rng)
            variants[(r["kaynak"], cond)].append((r["dosya"], img, labels))
    yamls = {k: write_set(args.work, "esli_%s_%s" % k, v) for k, v in variants.items()}
    lines += ["", "## Ayni val goruntulerinde kosul etkisi (mAP50 / recall)", "",
              "| model | kaynak | " + " | ".join(prep.CONDITIONS) + " |",
              "|---|---|" + "---|" * len(prep.CONDITIONS)]
    for name, model in models:
        for source in ("sard", "her"):
            cells = []
            for cond in prep.CONDITIONS:
                _, rec, m50, _ = score(model, yamls[(source, cond)], args.work)
                cells.append("%.3f / %.3f" % (m50, rec))
            lines.append("| %s | %s | %s |" % (name, source, " | ".join(cells)))
            print(lines[-1], flush=True)

    # 3) Training-vs-validation gap (clean tiles)   4) Larger inference sizes
    train_clean = [r for r in manifest if r["bolme"] == "train" and r["kosul"] == "temiz"]
    sets = {}
    for source in ("sard", "her"):
        sub = [r for r in train_clean if r["kaynak"] == source]
        idx = prep.rng_for("gap", source).choice(len(sub), 200, replace=False)
        sets[(source, "egitim")] = copy_set("egitim_" + source, [sub[i] for i in idx])
        sets[(source, "val")] = copy_set("valtemiz_" + source, [
            r for r in val if r["kaynak"] == source and r["kosul"] == "temiz"])
    sets[("genel", "val")] = copy_set("val_genel", val)
    lines += ["", "## Egitim ve val farki (temiz karolar, mAP50 / recall)", "",
              "| model | kaynak | egitim (200 karo) | val |", "|---|---|---|---|"]
    for name, model in models:
        for source in ("sard", "her"):
            a = score(model, sets[(source, "egitim")], args.work)
            b = score(model, sets[(source, "val")], args.work)
            lines.append("| %s | %s | %.3f / %.3f | %.3f / %.3f |" % (name, source, a[2], a[1], b[2], b[1]))
            print(lines[-1], flush=True)
    lines += ["", "## Egitmeden buyuk girdi (mAP50 / recall)", "",
              "| model | alt kume | 640 | 800 | 960 |", "|---|---|---|---|---|"]
    for name, model in models:
        for key in (("genel", "val"), ("sard", "val"), ("her", "val")):
            cells = []
            for size in (640, 800, 960):
                s = score(model, sets[key], args.work, size)
                cells.append("%.3f / %.3f" % (s[2], s[1]))
            lines.append("| %s | %s | %s |" % (name, key[0] if key[0] == "genel" else key[0] + " temiz",
                                              " | ".join(cells)))
            print(lines[-1], flush=True)

    with open(os.path.join(args.out, "hata_analizi.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("DONE")


if __name__ == "__main__":
    main()
