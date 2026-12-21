"""Ham ve iyileştirilmiş görüntü üzerindeki çıkarımı tek görüntüde yan yana gösterir.

Kullanım (proje kökünden):
  python scripts/evaluation/side_by_side.py --source <görüntü klasörü> --out results/side_by_side \
      [--weights weights/<model>.pt] [--labels <YOLO etiket klasörü>] [--enhance adaptive|dcp|clahe] [--limit N]

Her görüntü için tek bir JPEG üretilir:
  sol panel  = HAM görüntü + modelin tespitleri (projenin standart çalışma biçimi)
  sağ panel  = İYİLEŞTİRİLMİŞ görüntü + modelin tespitleri (varsayılan: adaptif seçim; net karede sağ panel solla aynıdır)
  HUD        = sol üstte kompakt etiket: görüntü türü (temiz / sisli: hafif-orta-yoğun), insan sayısı, iyileştirme var/yok
  yeşil kutu = gerçek etiket (--labels verilirse), sarı kutu = tespit

Çıkarım her iki panelde de aynı ağırlık ve aynı dilimleme ayarıyla yapılır (pipeline.Pipeline);
yalnızca girdi (ham / iyileştirilmiş) değişir. İyileştirme karo başına uygulanır, bu yüzden sağ panel
karoların birleşimidir (bindirmeli bölgelerde son karo yazılır).
"""
import argparse
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from hud import annotate  # noqa: E402
from pipeline import CONF, TILE, Pipeline, read_frames, tile_starts  # noqa: E402

PANEL_W = 1280  # çıktıda her panelin genişliği (büyük kareler küçültülür)


def enhanced_frame(pipe, frame, cls):
    """Karo başına iyileştirmeyi uygulayıp kareyi yeniden birleştirir (yalnızca gösterim için)."""
    out = frame.copy()
    H, W = frame.shape[:2]
    for y in tile_starts(H):
        for x in tile_starts(W):
            tile, _, _ = pipe._enhance(frame[y:y + TILE, x:x + TILE], cls)
            out[y:y + TILE, x:x + TILE] = tile
    return out


def read_labels(label_dir, name, shape):
    """YOLO biçimli etiketi (sınıf cx cy w h, 0-1) piksel xyxy kutularına çevirir."""
    path = os.path.join(label_dir, os.path.splitext(name)[0] + ".txt")
    if not os.path.isfile(path):
        return []
    H, W = shape[:2]
    boxes = []
    for line in open(path, encoding="utf-8"):
        p = line.split()
        if len(p) >= 5:
            cx, cy, w, h = (float(v) for v in p[1:5])
            boxes.append(((cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H))
    return boxes


def panel(img, boxes, info, gt, original, enhanced):
    """Kutuları ve HUD'u çizip paneli PANEL_W genişliğine küçültür. Tür, orijinal kareden belirlenir."""
    out = annotate(img, boxes, info, gt, analysis_frame=original, enhanced=enhanced)
    scale = PANEL_W / img.shape[1]
    return cv2.resize(out, (PANEL_W, int(img.shape[0] * scale)), interpolation=cv2.INTER_AREA)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True, help="görüntü ya da görüntü klasörü")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "side_by_side"))
    ap.add_argument("--weights", default=os.path.join(ROOT, "weights", "yolo26n_final.pt"))
    ap.add_argument("--labels", default=None, help="YOLO etiket klasörü (verilirse gerçek kutular yeşil çizilir)")
    ap.add_argument("--enhance", choices=("adaptive", "dcp", "clahe"), default="adaptive")
    ap.add_argument("--conf", type=float, default=CONF)
    ap.add_argument("--device", default=None)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    raw = Pipeline(args.weights, "tiled", "none", 1, args.conf, device=args.device)
    enh = Pipeline(args.weights, "tiled", args.enhance, 1, args.conf, device=args.device)
    frames, _ = read_frames(args.source)
    for i, (name, frame) in enumerate(frames):
        if args.limit and i >= args.limit:
            break
        b0, s0, _ = raw.process(frame)
        b1, s1, info = enh.process(frame)
        shown = enhanced_frame(enh, frame, info["class"])
        gt = read_labels(args.labels, name, frame.shape) if args.labels else []
        left = panel(frame, b0, {}, gt, frame, False)
        right = panel(shown, b1, info, gt, frame, any(m != "yok" for m in info["methods"]))   # net karede ham ile aynı
        h = max(left.shape[0], right.shape[0])
        pad = lambda p: np.vstack([p, np.zeros((h - p.shape[0], PANEL_W, 3), np.uint8)])
        path = os.path.join(args.out, os.path.splitext(name)[0] + "_yan_yana.jpg")
        cv2.imencode(".jpg", np.hstack([pad(left), pad(right)]), [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tofile(path)
        print("%s: ham %d tespit, iyileştirilmiş %d tespit (%s)" % (name, len(b0), len(b1), info["class"]))


if __name__ == "__main__":
    main()
