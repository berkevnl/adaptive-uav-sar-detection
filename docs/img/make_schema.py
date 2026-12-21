"""Projenin çalışma şemasını (docs/img/sema.png) GERÇEK bir test görüntüsü üzerinden çizer.

Tek akış, beş adım; aynı fotoğraf her adımda nasıl dönüştüğü gösterilir. Teknik terim yoktur: sunum ve README için.

Kullanım (proje kökünden):
  python docs/img/make_schema.py --weights weights/<model>.pt --image <görüntü> [--model "YOLOv8n"] [--device cpu]
"""
import argparse
import os
import sys

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from hud import annotate, condition, draw_boxes  # noqa: E402
from pipeline import TILE, Pipeline, read_frames, tile_starts  # noqa: E402

NAVY, BLUE, GREEN, ORANGE, GRAY = "#1f3a5f", "#2f6db5", "#2e8b57", "#e08a1e", "#6b7280"
THUMB_H = 2.2   # küçük resim yüksekliği (şema birimi)


def rgb(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def small(img, width=900):
    s = width / img.shape[1]
    return cv2.resize(img, (width, int(img.shape[0] * s)), interpolation=cv2.INTER_AREA)


def tiles_overlay(frame):
    """Parça ızgarasını (bindirmeli) renkli çerçevelerle çizer."""
    out = frame.copy()
    H, W = frame.shape[:2]
    th = max(3, W // 500)
    palette = [(255, 160, 40), (60, 200, 120), (240, 90, 90), (90, 150, 255)]
    k = 0
    for y in tile_starts(H):
        for x in tile_starts(W):
            cv2.rectangle(out, (x, y), (x + TILE - 1, y + TILE - 1), palette[k % 4], th)
            k += 1
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--image", required=True)
    ap.add_argument("--model", default="")
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default=os.path.join(ROOT, "docs", "img", "sema.png"))
    a = ap.parse_args()

    frame = next(read_frames(a.image)[0])[1]
    pipe = Pipeline(a.weights, "tiled", "none", 1, device=a.device)
    boxes, scores, info = pipe.process(frame)
    cond_text, _ = condition(frame)

    # ---- adım görüntüleri
    s1 = small(frame)
    s3 = small(tiles_overlay(frame))
    s4 = tiles_overlay(frame)
    draw_boxes(s4, boxes, (0, 255, 255), thickness=max(4, frame.shape[1] // 300))
    s4 = small(s4)
    s5 = small(annotate(frame, boxes, info))

    fig, ax = plt.subplots(figsize=(19, 6.4), dpi=130)
    ax.set_xlim(0, 19); ax.set_ylim(0, 6.4); ax.axis("off")
    ax.text(9.5, 6.05, "Çalışma mantığı: İHA görüntüsünden kazazede tespiti", ha="center",
            fontsize=21, fontweight="bold", color=NAVY)

    cw, gap, y0 = 3.3, 0.45, 0.55            # kart genişliği, kartlar arası boşluk, kart tabanı
    ch = 4.55
    xs = [0.25 + i * (cw + gap) for i in range(5)]
    steps = [
        ("1", "İHA görüntüsü", "fotoğraf ya da video karesi", NAVY),
        ("2", "Görüntü durumu ölçülür", "net mi, sisli mi, karanlık mı?", BLUE),
        ("3", "Parçalara bölünür", "küçük insanlar kaybolmasın diye\n640×640 parçalar", BLUE),
        ("4", "Model insan arar", "her parçada ayrı ayrı", GREEN),
        ("5", "Sonuç", "parçalar birleşir, aynı kişi\niki kez sayılmaz", ORANGE),
    ]
    for (n, title, sub, color), x in zip(steps, xs):
        ax.add_patch(FancyBboxPatch((x, y0), cw, ch, boxstyle="round,pad=0.02,rounding_size=0.15",
                                    fc="white", ec=color, lw=2.6))
        ax.add_patch(plt.Circle((x + 0.38, y0 + ch - 0.4), 0.27, color=color))
        ax.text(x + 0.38, y0 + ch - 0.41, n, ha="center", va="center", color="white", fontsize=15, fontweight="bold")
        ax.text(x + 0.8, y0 + ch - 0.4, title, ha="left", va="center", fontsize=13.5, fontweight="bold", color=color)
        ax.text(x + cw / 2, y0 + 0.62, sub, ha="center", va="center", fontsize=11.5, color=GRAY)
    for i in range(4):
        ax.add_patch(FancyArrowPatch((xs[i] + cw + 0.04, y0 + ch / 2), (xs[i + 1] - 0.04, y0 + ch / 2),
                                     arrowstyle="-|>", mutation_scale=24, lw=2.8, color=NAVY))

    def thumb(img, x, y=None):
        h = THUMB_H
        w = h * img.shape[1] / img.shape[0]
        if w > cw - 0.3:
            w = cw - 0.3
            h = w * img.shape[0] / img.shape[1]
        yb = (y if y is not None else y0 + 1.15 + (THUMB_H - h) / 2)
        ax.imshow(rgb(img), extent=(x + (cw - w) / 2, x + (cw + w) / 2, yb, yb + h), aspect="auto", zorder=3)
        ax.add_patch(Rectangle((x + (cw - w) / 2, yb), w, h, fill=False, ec="#9ca3af", lw=1, zorder=4))

    thumb(s1, xs[0])
    # adım 2: durum çipleri + isteğe bağlı iyileştirme
    chips = [("Temiz", "#3aa86a"), ("Sisli", "#e0a020"), ("Karanlık", "#5a78e0")]
    active = 0 if cond_text.startswith("Temiz") else (1 if cond_text.startswith("Sisli") else 2)
    cx = xs[1] + 0.3
    for i, (t, col) in enumerate(chips):
        on = i == active
        ax.add_patch(FancyBboxPatch((cx + i * 1.03, y0 + 2.55), 0.95, 0.5, boxstyle="round,pad=0.01,rounding_size=0.1",
                                    fc=col if on else "#f3f4f6", ec=col, lw=2))
        ax.text(cx + i * 1.03 + 0.475, y0 + 2.8, t, ha="center", va="center", fontsize=11,
                fontweight="bold", color="white" if on else GRAY)
    ax.text(xs[1] + cw / 2, y0 + 2.25, "→ " + cond_text, ha="center", va="center", fontsize=13, fontweight="bold", color=NAVY)
    ax.add_patch(FancyBboxPatch((xs[1] + 0.25, y0 + 1.1), cw - 0.5, 0.85, boxstyle="round,pad=0.01,rounding_size=0.1",
                                fc="white", ec=ORANGE, lw=2, ls="--"))
    ax.text(xs[1] + cw / 2, y0 + 1.68, "İsteğe bağlı: sis giderme", ha="center", va="center", fontsize=11, fontweight="bold", color=ORANGE)
    ax.text(xs[1] + cw / 2, y0 + 1.33, "varsayılan KAPALI (ham görüntü)", ha="center", va="center", fontsize=10.5, color=ORANGE)
    thumb(s3, xs[2])
    thumb(s4, xs[3])
    thumb(s5, xs[4])

    ax.text(9.5, 0.2, "Çıktıda sol üstte görüntü türü ve sis düzeyi, bulunan insan sayısı ve iyileştirme durumu yazar."
            + (("   Model: " + a.model) if a.model else ""), ha="center", fontsize=11.5, color=GRAY, style="italic")
    fig.savefig(a.out, bbox_inches="tight", facecolor="white")
    print("Yazıldı:", a.out, "| tür:", cond_text, "| tespit:", len(boxes))


if __name__ == "__main__":
    main()
