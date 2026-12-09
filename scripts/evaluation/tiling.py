"""Tiled inference (640 px tiles, stride 512) for the person detector. Four subcommands:

  compare   single pass (whole frame, letterboxed to 640) vs tiling, at conf 0.25 and 0.10
  sweep     grid of conf x NMS IoU values on raw tile detections
  variants  stride, TTA and second 800 px scale variants
  map       full-frame mAP50 plus P/R at conf 0.25 (validation; --holdout adds the 32-frame
            HERIDAL holdout)

Usage (from the repository root):
  python scripts/evaluation/tiling.py map --model <best.pt> --out map_results.csv --holdout
Environment variables: PROJECT_ROOT, HERIDAL_ROOT (validation copy), HERIDAL_FULL_ROOT (full HERIDAL).
"""
import argparse
import csv
import glob
import os
import xml.etree.ElementTree as ET

import cv2
import numpy as np
import torch
from torchvision.ops import nms as tv_nms
from ultralytics import YOLO

PROJECT_ROOT = os.environ.get("PROJECT_ROOT", ".")
MANIFEST = PROJECT_ROOT + "/dataset/manifest.csv"
SARD = PROJECT_ROOT + "/sardd.v1-aaa.yolo26"
HERIDAL_VAL = os.environ.get("HERIDAL_ROOT", PROJECT_ROOT + "/_calisma/heridal_val_kaynak")
HERIDAL_FULL = os.environ.get("HERIDAL_FULL_ROOT", PROJECT_ROOT + "/heridal_keras_retinanet_voc")
HERIDAL_SCALE = 0.75          # same scale as in training
TILE, STRIDE = 640, 512
HOLDOUT_SCENES = {"GRO", "BLI", "CAB", "MOB"}   # scenes that do not appear in the manifest


# ---------- data ----------
def _heridal(root, name):
    img = cv2.imread(root + "/JPEGImages/" + name)
    xml = ET.parse(root + "/Annotations/" + name[:-4] + ".xml").getroot()
    boxes = [[float(o.findtext("bndbox/" + k)) * HERIDAL_SCALE for k in ("xmin", "ymin", "xmax", "ymax")]
             for o in xml.findall("object")]
    img = cv2.resize(img, (int(round(img.shape[1] * HERIDAL_SCALE)), int(round(img.shape[0] * HERIDAL_SCALE))),
                     interpolation=cv2.INTER_AREA)
    return img, np.array(boxes, np.float32).reshape(-1, 4)


def _yolo_boxes(path, W, H):
    """YOLO label file -> pixel boxes (x1, y1, x2, y2)."""
    out = []
    for line in open(path, encoding="utf-8"):
        p = line.split()
        if len(p) == 5:
            _, xc, yc, w, h = map(float, p)
            out.append([(xc - w / 2) * W, (yc - h / 2) * H, (xc + w / 2) * W, (yc + h / 2) * H])
    return np.array(out, np.float32).reshape(-1, 4)


def val_frames():
    """Validation frames that were not used in training (HERIDAL at 0.75 scale, SARD at full resolution)."""
    rows = list(csv.DictReader(open(MANIFEST, encoding="utf-8")))
    val = [r for r in rows if r["bolme"] == "val"]
    out = []
    for name in sorted({r["orijinal"] for r in val if r["kaynak"] == "her"}):
        img, gt = _heridal(HERIDAL_VAL, name)
        out.append(("heridal", name, img, gt))
    for name in sorted({r["orijinal"] for r in val if r["kaynak"] == "sard"}):
        split = next(s for s in ["train", "valid", "test"] if os.path.exists("%s/%s/images/%s" % (SARD, s, name)))
        img = cv2.imread("%s/%s/images/%s" % (SARD, split, name))
        H, W = img.shape[:2]
        out.append(("sard", name, img, _yolo_boxes("%s/%s/labels/%s.txt" % (SARD, split, name[:-4]), W, H)))
    return out


def holdout_frames():
    """HERIDAL frames from 4 scenes that never appear in training (32 frames)."""
    out = []
    for p in sorted(glob.glob(HERIDAL_FULL + "/JPEGImages/*.jpg")):
        name = os.path.basename(p)
        if name.split("_")[1] in HOLDOUT_SCENES and os.path.exists(HERIDAL_FULL + "/Annotations/" + name[:-4] + ".xml"):
            img, gt = _heridal(HERIDAL_FULL, name)
            out.append(("holdout", name, img, gt))
    return out


# ---------- inference ----------
def _starts(total, stride=STRIDE):
    last = max(total - TILE, 0)
    xs = list(range(0, last + 1, stride))
    if xs[-1] != last:
        xs.append(last)
    return xs


def tile_raw(model, img, stride=STRIDE, tta=False, scale800=False, conf=0.05, bs=16):
    """Detections from all tiles, mapped to frame coordinates; NMS is not applied."""
    H, W = img.shape[:2]
    tiles, offs = [], []
    for y in _starts(H, stride):
        for x in _starts(W, stride):
            tiles.append(img[y:y + TILE, x:x + TILE])
            offs.append((x, y))
    B, S = [], []

    def add(res, chunk_offs, factor):
        for (x, y), r in zip(chunk_offs, res):
            b = r.boxes.xyxy.cpu().numpy() * factor
            s = r.boxes.conf.cpu().numpy()
            if len(b):
                B.append(b + np.array([x, y, x, y], np.float32))
                S.append(s)

    for i in range(0, len(tiles), bs):
        chunk, co = tiles[i:i + bs], offs[i:i + bs]
        add(model.predict(chunk, imgsz=TILE, conf=conf, augment=tta, verbose=False), co, 1.0)
        if scale800:
            big = [cv2.resize(t, (800, 800), interpolation=cv2.INTER_LINEAR) for t in chunk]
            add(model.predict(big, imgsz=800, conf=conf, augment=tta, verbose=False), co, TILE / 800.0)
    if not B:
        return np.zeros((0, 4), np.float32), np.zeros(0, np.float32)
    return np.concatenate(B), np.concatenate(S)


def predict_whole(model, img, conf=0.10):
    """Single pass: whole frame letterboxed to 640."""
    r = model.predict(img, imgsz=TILE, conf=conf, verbose=False)[0]
    return r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()


def nms_keep(b, s, iou):
    if len(b) == 0:
        return b, s
    k = tv_nms(torch.tensor(b), torch.tensor(s), iou).numpy()
    return b[k], s[k]


# ---------- metrics ----------
def _iou(a, b):
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), np.float32)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]); bb = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (aa[:, None] + bb[None, :] - inter + 1e-9)


def match_frame(pred, score, gt, thr=0.5):
    """Greedy one-to-one matching by score (IoU >= thr). Returns a true-positive flag per prediction."""
    tp = np.zeros(len(pred), np.float32)
    if len(gt) and len(pred):
        M = _iou(pred, gt)
        matched = np.zeros(len(gt), bool)
        for i in np.argsort(-score):
            cand = np.where(~matched)[0]
            if len(cand) == 0:
                break
            j = cand[np.argmax(M[i][cand])]
            if M[i][j] >= thr:
                matched[j] = True
                tp[i] = 1
    return tp


def average_precision(scores, tp, n_gt):
    """All-point interpolated AP (VOC 2010+)."""
    order = np.argsort(-scores)
    tp = tp[order]
    tpc = np.cumsum(tp); fpc = np.cumsum(1 - tp)
    rec = tpc / max(n_gt, 1)
    prec = tpc / np.maximum(tpc + fpc, 1e-9)
    mrec = np.concatenate([[0.0], rec, [1.0]]); mpre = np.concatenate([[0.0], prec, [0.0]])
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def _count(acc, key, n, gt, tp, fp):
    a = acc.setdefault(key, dict(n=0, gt=0, tp=0, fp=0))
    a["n"] += n; a["gt"] += gt; a["tp"] += tp; a["fp"] += fp


def _rates(a):
    return dict(frames=a["n"], recall=round(a["tp"] / max(a["gt"], 1), 4),
                precision=round(a["tp"] / max(a["tp"] + a["fp"], 1), 4),
                fp_per_frame=round(a["fp"] / max(a["n"], 1), 2))


# ---------- subcommands ----------
def cmd_compare(model, frames):
    rows = []
    for method in ("single_pass", "tiling_512_nms0.5"):
        acc = {}
        for group, _, img, gt in frames:
            if method == "single_pass":
                b, s = predict_whole(model, img, 0.10)
            else:
                b, s = nms_keep(*tile_raw(model, img, conf=0.10), 0.5)
            for conf in (0.25, 0.10):
                m = s >= conf
                tp = match_frame(b[m], s[m], gt)
                for key in ("all", group):
                    _count(acc, (conf, key), 1, len(gt), int(tp.sum()), int(m.sum() - tp.sum()))
        for (conf, key), a in sorted(acc.items(), key=lambda kv: (kv[0][1], -kv[0][0])):
            rows.append(dict(method=method, subset=key, conf=conf, **_rates(a)))
    return rows


def cmd_sweep(model, frames, conf_min=0.05):
    raw = [(gt, *tile_raw(model, img, conf=conf_min)) for _, _, img, gt in frames]
    rows = []
    for iou in (0.3, 0.5, 0.7):
        for conf in (0.10, 0.25, 0.35, 0.50):
            acc = {}
            for gt, b, s in raw:
                b2, s2 = nms_keep(b, s, iou)
                m = s2 >= conf
                tp = match_frame(b2[m], s2[m], gt)
                _count(acc, "all", 1, len(gt), int(tp.sum()), int(m.sum() - tp.sum()))
            rows.append(dict(nms_iou=iou, conf=conf, subset="all", **_rates(acc["all"])))
    return rows


def cmd_variants(model, frames, stride=STRIDE, tta=False, scale800=False):
    raw = [(group, gt, *tile_raw(model, img, stride=stride, tta=tta, scale800=scale800, conf=0.05))
           for group, _, img, gt in frames]
    rows = []
    for iou in (0.3, 0.5):
        for conf in (0.25, 0.35):
            acc = {}
            for group, gt, b, s in raw:
                b2, s2 = nms_keep(b, s, iou)
                m = s2 >= conf
                tp = match_frame(b2[m], s2[m], gt)
                for key in ("all", group):
                    _count(acc, key, 1, len(gt), int(tp.sum()), int(m.sum() - tp.sum()))
            for key, a in acc.items():
                rows.append(dict(stride=stride, tta=int(tta), scale800=int(scale800), nms_iou=iou,
                                 conf=conf, subset=key, **_rates(a)))
    return rows


def cmd_map(model, groups, nms_iou=0.3, conf_op=0.25):
    rows = []
    for gname, items in groups.items():
        if not items:
            continue
        all_s, all_tp, n_gt = [], [], 0
        acc = {}
        for _, _, img, gt in items:
            b, s = nms_keep(*tile_raw(model, img, conf=0.001), nms_iou)
            all_s.append(s); all_tp.append(match_frame(b, s, gt)); n_gt += len(gt)
            m = s >= conf_op
            tp = match_frame(b[m], s[m], gt)
            _count(acc, "op", 1, len(gt), int(tp.sum()), int(m.sum() - tp.sum()))
        ap = average_precision(np.concatenate(all_s), np.concatenate(all_tp), n_gt)
        a = acc["op"]
        rows.append(dict(subset=gname, mAP50=round(ap, 4), recall_conf025=round(a["tp"] / max(a["gt"], 1), 4),
                         precision_conf025=round(a["tp"] / max(a["tp"] + a["fp"], 1), 4),
                         fp_per_frame_conf025=round(a["fp"] / a["n"], 2), frames=len(items), gt=n_gt))
        print(rows[-1], flush=True)
    return rows


def write_csv(rows, out):
    if not rows:
        print("no rows"); return
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, rows[0].keys()); w.writeheader(); w.writerows(rows)
    print("written", out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    for name in ("compare", "sweep", "variants", "map"):
        p = sub.add_parser(name)
        p.add_argument("--model", required=True)
        p.add_argument("--out", required=True)
        p.add_argument("--limit", type=int, default=0, help="only the first N frames (for testing)")
        if name == "variants":
            p.add_argument("--stride", type=int, default=STRIDE)
            p.add_argument("--tta", action="store_true")
            p.add_argument("--scale800", action="store_true")
        if name == "map":
            p.add_argument("--holdout", action="store_true", help="also evaluate the 32-frame HERIDAL holdout")
    a = ap.parse_args()
    model = YOLO(a.model)
    if a.command == "map":
        groups = {"validation": val_frames()}
        if a.holdout:
            groups["holdout32"] = holdout_frames()
        if a.limit:
            groups = {k: v[:a.limit] for k, v in groups.items()}
        write_csv(cmd_map(model, groups), a.out)
        return
    frames = val_frames()
    if a.limit:
        frames = frames[:a.limit]
    if a.command == "compare":
        write_csv(cmd_compare(model, frames), a.out)
    elif a.command == "sweep":
        write_csv(cmd_sweep(model, frames), a.out)
    elif a.command == "variants":
        write_csv(cmd_variants(model, frames, stride=a.stride, tta=a.tta, scale800=a.scale800), a.out)


if __name__ == "__main__":
    main()
