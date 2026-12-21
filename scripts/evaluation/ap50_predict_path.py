"""Karo düzeyi AP50'yi `predict` yolundan hesaplar (Ultralytics `val` kullanmadan).

Neden var: Ultralytics `.pt` doğrulaması varsayılan olarak `rect=True` kullanır ve 640x640 karoyu
672x672'ye gri (114) dolguyla taşır. Dışa aktarılan modeller (ONNX, TensorRT) sabit 640x640 girdi alır.
Bu betik girdi boyutunu kendisi belirler (--pad), böylece aynı ağırlık ile farklı girdiler adil karşılaştırılır
(bkz. scripts/README.md, 672 bulgusu bölümü).

Kullanım (proje kökünden):
  python scripts/evaluation/ap50_predict_path.py --weights weights/e0_best.pt \\
      --images <dataset>/images/val --labels <dataset>/labels/val --pad 0     # 640 düz girdi
  python scripts/evaluation/ap50_predict_path.py ... --pad 16                  # 16 px dolgu, 672 girdi
  python scripts/evaluation/ap50_predict_path.py --weights model.onnx ... --device cpu

Eşleştirme: tespitler güvene göre sıralanır, IoU >= 0.5 olan eşleşmemiş en yüksek IoU'lu etiketle eşleşir;
AP, Ultralytics'in compute_ap (101 nokta) fonksiyonuyla hesaplanır.
"""
import argparse
import glob
import os

import cv2
import numpy as np
from ultralytics import YOLO
from ultralytics.utils.metrics import compute_ap

TILE = 640


def read_gt(label_dir, stem):
    """YOLO etiketini piksel xyxy'ye çevirir (640x640 karo)."""
    f = os.path.join(label_dir, stem + ".txt")
    rows = []
    if os.path.exists(f):
        with open(f, encoding="utf-8") as fh:
            rows = [list(map(float, ln.split())) for ln in fh if ln.strip()]
    if not rows:
        return np.zeros((0, 4))
    a = np.array(rows)[:, 1:5] * TILE
    return np.stack([a[:, 0] - a[:, 2] / 2, a[:, 1] - a[:, 3] / 2,
                     a[:, 0] + a[:, 2] / 2, a[:, 1] + a[:, 3] / 2], 1)


def iou_matrix(a, b):
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    area = lambda x: (x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1])
    return inter / (area(a)[:, None] + area(b)[None, :] - inter + 1e-9)


def ap50(weights, images, labels, pad=0, device=None, conf=0.001, iou=0.7, max_det=300):
    model = YOLO(weights, task="detect")
    confs, tps, n_gt = [], [], 0
    files = sorted(glob.glob(os.path.join(images, "*.jpg")))
    for f in files:
        img = cv2.imdecode(np.fromfile(f, np.uint8), cv2.IMREAD_COLOR)
        gt = read_gt(labels, os.path.splitext(os.path.basename(f))[0]) + pad
        n_gt += len(gt)
        if pad:
            img = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(114, 114, 114))
        r = model.predict(img, imgsz=TILE + 2 * pad, conf=conf, iou=iou, max_det=max_det,
                          device=device, verbose=False)[0]
        boxes, c = r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()
        order = np.argsort(-c)
        boxes, c = boxes[order], c[order]
        tp = np.zeros(len(boxes), bool)
        if len(boxes) and len(gt):
            m, used = iou_matrix(boxes, gt), set()
            for i in range(len(boxes)):
                cand = [(m[i, j], j) for j in range(len(gt)) if j not in used and m[i, j] >= 0.5]
                if cand:
                    j = max(cand)[1]
                    used.add(j)
                    tp[i] = True
        confs.append(c)
        tps.append(tp)
    c, tp = np.concatenate(confs), np.concatenate(tps)
    tp = tp[np.argsort(-c)]
    tpc, fpc = np.cumsum(tp), np.cumsum(~tp)
    recall = tpc / max(n_gt, 1)
    precision = tpc / (tpc + fpc + 1e-16)
    ap, _, _ = compute_ap(recall, precision)
    return float(ap), len(files), n_gt


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", required=True, help=".pt, .onnx ya da .engine")
    ap.add_argument("--images", required=True, help="doğrulama görüntüleri (640x640 .jpg)")
    ap.add_argument("--labels", required=True, help="YOLO etiket klasörü")
    ap.add_argument("--pad", type=int, default=0, help="her kenara eklenecek gri dolgu (px); girdi 640+2*pad olur")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    value, n_img, n_gt = ap50(args.weights, args.images, args.labels, args.pad, args.device)
    print("AP50 %.4f  (%d görüntü, %d etiket, girdi %dx%d)" % (value, n_img, n_gt, 640 + 2 * args.pad, 640 + 2 * args.pad))


if __name__ == "__main__":
    main()
