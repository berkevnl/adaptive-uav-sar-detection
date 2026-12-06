"""Extra training data for the E4 experiment (Cyprus, Manipal, WiSARD).

Subcommands:
  select-wisard  Takes every 15th frame of each WiSARD sequence, removes near-duplicates
                 with a pixel-similarity test, and keeps 1 in 10 empty frames.
                 Output: <PROJECT_ROOT>/_calisma/wisard_nihai/train
  build-tiles    Copies the main training set to _calisma/dataset_e4 and adds Cyprus,
                 Manipal and WiSARD tiles (640 px, stride 512, a box is kept if >= 50%
                 of it is visible). The validation split is not changed.

Environment variables: PROJECT_ROOT, WISARD_ROOT, CYPRUS_ROOT, MANIPAL_ROOT
"""
import argparse
import collections
import csv
import glob
import os
import re
import shutil

import cv2
import numpy as np
from PIL import Image

PROJECT_ROOT = os.environ.get("PROJECT_ROOT", ".")
WISARD_ROOT = os.environ.get("WISARD_ROOT", "./raw_data/WiSARDv1")
CYPRUS_ROOT = os.environ.get("CYPRUS_ROOT", "./raw_data/cyprus_hafif_dataset")
MANIPAL_ROOT = os.environ.get("MANIPAL_ROOT", "./raw_data/manipal-uav-hafif")
TILE, STRIDE, MIN_VISIBLE = 640, 512, 0.5
FRAME_STEP = 15          # take every 15th frame of a sequence
SIMILARITY_THRESHOLD = 2.0   # mean gray difference on a 64x36 thumbnail; below = duplicate
EMPTY_RATIO = 10         # keep 1 of every 10 empty frames


# ---------- select-wisard ----------
def _label_count(src_dir, img_path):
    stem = os.path.splitext(os.path.basename(img_path))[0]
    with open(src_dir + "/labels/" + stem + ".txt") as f:
        return len([line for line in f.read().splitlines() if line.strip()])


def _thumb(path):
    im = Image.open(path)
    im.draft("L", (256, 144))
    return np.asarray(im.convert("L").resize((64, 36), Image.BILINEAR), dtype=float)


def select_wisard():
    src_dir = WISARD_ROOT + "/train"
    out_dir = PROJECT_ROOT + "/_calisma/wisard_nihai/train"
    os.makedirs(out_dir + "/images", exist_ok=True)
    os.makedirs(out_dir + "/labels", exist_ok=True)

    # group frames by sequence and sort them by frame number
    sequences = collections.defaultdict(list)
    for path in glob.glob(src_dir + "/images/*"):
        stem = os.path.splitext(os.path.basename(path))[0]
        m = re.search(r"_(\d+)$", stem)
        sequences[stem[: m.start()] if m else stem].append((int(m.group(1)) if m else 0, path))

    candidates = []
    for items in sequences.values():
        items.sort()
        candidates += [items[pos][1] for pos in range(0, len(items), FRAME_STEP)]

    positive = [p for p in candidates if _label_count(src_dir, p) > 0]
    negative = [p for p in candidates if _label_count(src_dir, p) == 0][::EMPTY_RATIO]

    # drop near-duplicates (in frame-path order)
    selected, kept_thumbs = [], []
    for path in sorted(positive + negative):
        t = _thumb(path)
        if any(np.abs(t - k).mean() < SIMILARITY_THRESHOLD for k in kept_thumbs):
            continue
        kept_thumbs.append(t)
        selected.append(path)

    rows = []
    for path in selected:
        stem = os.path.splitext(os.path.basename(path))[0]
        shutil.copy2(path, out_dir + "/images/" + os.path.basename(path))
        shutil.copy2(src_dir + "/labels/" + stem + ".txt", out_dir + "/labels/" + stem + ".txt")
        rows.append((os.path.basename(path), _label_count(src_dir, path)))
    with open(PROJECT_ROOT + "/_calisma/wisard_nihai/selection_list.csv", "w", newline="",
              encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["file", "objects"])
        writer.writerows(rows)
    print("selected", len(selected), "with people", sum(1 for _, n in rows if n > 0),
          "objects", sum(n for _, n in rows))


# ---------- build-tiles ----------
def _starts(total):
    last = max(total - TILE, 0)
    xs = list(range(0, last + 1, STRIDE))
    if xs[-1] != last:
        xs.append(last)
    return xs


def _tile_image(img_path, lbl_path, prefix, out_img, out_lbl):
    """Cuts one source image into tiles and writes each tile that contains a visible box."""
    img = cv2.imread(img_path)
    H, W = img.shape[:2]
    boxes = []
    with open(lbl_path) as f:
        for line in f.read().splitlines():
            parts = line.split()
            if len(parts) == 5:
                _, xc, yc, w, h = map(float, parts)
                boxes.append([(xc - w / 2) * W, (yc - h / 2) * H, (xc + w / 2) * W, (yc + h / 2) * H])
    boxes = np.array(boxes, np.float32).reshape(-1, 4)
    stem = re.sub(r"[ ().]", "", os.path.splitext(os.path.basename(img_path))[0])
    count = 0
    for y in _starts(H):
        for x in _starts(W):
            keep = []
            for x1, y1, x2, y2 in boxes:
                area = (x2 - x1) * (y2 - y1)
                ix1, iy1 = max(x1, x), max(y1, y)
                ix2, iy2 = min(x2, x + TILE), min(y2, y + TILE)
                if ix2 <= ix1 or iy2 <= iy1 or (ix2 - ix1) * (iy2 - iy1) / max(area, 1e-9) < MIN_VISIBLE:
                    continue
                keep.append([(ix1 - x) / TILE, (iy1 - y) / TILE, (ix2 - x) / TILE, (iy2 - y) / TILE])
            if not keep:
                continue  # empty tiles are not added
            name = "%s_%s_y%04d_x%04d" % (prefix, stem, y, x)
            cv2.imwrite(out_img + "/" + name + ".jpg", img[y:y + TILE, x:x + TILE],
                        [cv2.IMWRITE_JPEG_QUALITY, 95])
            with open(out_lbl + "/" + name + ".txt", "w") as f:
                for x1, y1, x2, y2 in keep:
                    f.write("0 %.6f %.6f %.6f %.6f\n" % ((x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1))
            count += 1
    return count


def build_tiles():
    main_set = PROJECT_ROOT + "/dataset"
    copy_dir = PROJECT_ROOT + "/_calisma/dataset_e4"
    if not os.path.exists(copy_dir):
        shutil.copytree(main_set, copy_dir)  # the main dataset itself is never modified
    out_img, out_lbl = copy_dir + "/images/train", copy_dir + "/labels/train"
    sources = [
        ("cyprus", CYPRUS_ROOT + "/train", CYPRUS_ROOT + "/annotations", "jpg"),
        ("manipal", MANIPAL_ROOT + "/train", MANIPAL_ROOT + "/annotations", "png"),
    ]
    totals = {}
    for name, img_dir, ann_dir, ext in sources:
        totals[name] = sum(
            _tile_image(p, ann_dir + "/" + os.path.splitext(os.path.basename(p))[0] + ".txt",
                        name, out_img, out_lbl)
            for p in sorted(glob.glob(img_dir + "/*." + ext)))
    wisard_dir = PROJECT_ROOT + "/_calisma/wisard_nihai/train"
    totals["wisard"] = sum(
        _tile_image(p, wisard_dir + "/labels/" + os.path.splitext(os.path.basename(p))[0] + ".txt",
                    "wisard", out_img, out_lbl)
        for p in sorted(glob.glob(wisard_dir + "/images/*")))
    print("tiles added", totals)
    print("training total", len(glob.glob(out_img + "/*.jpg")))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["select-wisard", "build-tiles"])
    args = ap.parse_args()
    select_wisard() if args.command == "select-wisard" else build_tiles()


if __name__ == "__main__":
    main()
