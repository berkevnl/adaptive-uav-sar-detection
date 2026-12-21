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


def tiles_overlay(frame, color=(255, 255, 255), alpha=1.0):
    """Anlaşılır olması için parça ızgarasını sade (üst üste binmeyen 640 px kareler) çizer.
    Gerçek çıkarımda parçalar %20 bindirmelidir; şemada gösterilmez."""
    out = frame.copy()
    H, W = frame.shape[:2]
    th = max(6, W // 300)
    for x in range(0, W, TILE):
        cv2.line(out, (x, 0), (x, H), color, th)
    for y in range(0, H, TILE):
        cv2.line(out, (0, y), (W, y), color, th)
    return cv2.addWeighted(out, alpha, frame, 1 - alpha, 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--image", required=True)
    ap.add_argument("--model", default="")
    ap.add_argument("--device", default=None)
    ap.add_argument("--crop", type=int, default=1920, help="kesit genişliği (px, 4:3); 0 = tüm görüntü")
    ap.add_argument("--out", default=os.path.join(ROOT, "docs", "img", "sema.png"))
    a = ap.parse_args()

    frame = next(read_frames(a.image)[0])[1]
    pipe = Pipeline(a.weights, "tiled", "none", 1, device=a.device)
    boxes, scores, info = pipe.process(frame)
    if a.crop and len(boxes):
        # Küçük resimlerde insanlar okunsun diye görüntüden, tespitlerin çevresinde bir kesit alınır;
        # çıkarım kesit üzerinde yeniden yapılır (şemadaki her adım aynı kesiti gösterir).
        cw_, ch_ = a.crop, a.crop * 3 // 4
        H, W = frame.shape[:2]
        cx, cy = (boxes[:, [0, 2]].mean(), boxes[:, [1, 3]].mean())
        x0 = int(min(max(cx - cw_ / 2, 0), max(W - cw_, 0)))
        y0 = int(min(max(cy - ch_ / 2, 0), max(H - ch_, 0)))
        frame = frame[y0:y0 + ch_, x0:x0 + cw_]
        boxes, scores, info = pipe.process(frame)
    cond_text, cond_key = condition(frame)

    # ---- adım görüntüleri
    s1 = small(frame)
    s3 = small(tiles_overlay(frame))
    s4 = tiles_overlay(frame, alpha=0.8)
    draw_boxes(s4, boxes, (0, 255, 255), thickness=max(8, frame.shape[1] // 160))
    s4 = small(s4)
    s5 = small(annotate(frame, boxes, info, hud_scale=2.3))

    from hud import draw_hud
    fig, ax = plt.subplots(figsize=(20, 13), dpi=110)
    ax.set_xlim(0, 20); ax.set_ylim(0, 13); ax.axis("off")
    ax.text(10, 12.55, "Çalışma mantığı", ha="center", fontsize=28, fontweight="bold", color=NAVY)
    ax.text(10, 12.0, "sisli İHA görüntülerinde kazazede tespiti", ha="center", fontsize=16, color=GRAY)

    CW, CH = 6.0, 5.35
    row_y = (6.1, 0.35)
    col_x = (0.3, 7.0, 13.7)
    LIGHT = "#d7dde6"

    def card(x, y, n, title, color=NAVY):
        ax.add_patch(FancyBboxPatch((x, y), CW, CH, boxstyle="round,pad=0.02,rounding_size=0.2",
                                    fc="white", ec=LIGHT, lw=2.2))
        ax.add_patch(plt.Circle((x + 0.55, y + CH - 0.5), 0.33, color=color))
        ax.text(x + 0.55, y + CH - 0.52, n, ha="center", va="center", color="white", fontsize=18, fontweight="bold")
        ax.text(x + 1.05, y + CH - 0.5, title, ha="left", va="center", fontsize=19, fontweight="bold", color=color)

    def thumb(img, x, y):
        asp = img.shape[0] / img.shape[1]
        w = min(CW - 0.5, 3.9 / asp)
        h = w * asp
        x0, y0_ = x + (CW - w) / 2, y + 0.3 + (3.95 - h) / 2
        ax.imshow(rgb(img), extent=(x0, x0 + w, y0_, y0_ + h), aspect="auto", zorder=3)
        ax.add_patch(Rectangle((x0, y0_), w, h, fill=False, ec="#b6bdc9", lw=1.2, zorder=4))

    def arrow(p1, p2):
        ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle="-|>", mutation_scale=30, lw=3.2, color="#9aa5b8"))

    pos = [(col_x[0], row_y[0]), (col_x[1], row_y[0]), (col_x[2], row_y[0]), (col_x[0], row_y[1]), (col_x[1], row_y[1]), (col_x[2], row_y[1])]
    card(*pos[0], "1", "Görüntü");          thumb(s1, *pos[0])
    card(*pos[1], "2", "Sis ölçümü")
    card(*pos[2], "3", "Parçalara bölme");  thumb(s3, *pos[2])
    card(*pos[3], "4", "İnsan tespiti", GREEN); thumb(s4, *pos[3])
    card(*pos[4], "5", "Sonuç", ORANGE);    thumb(s5, *pos[4])

    # --- adım 2: temiz / sisli + sis düzeyi (yalnızca görsel öğeler)
    x, y = pos[1]
    foggy = cond_text.startswith("Sisli")
    for i, (txt, on) in enumerate((("Temiz", not foggy), ("Sisli", foggy))):
        cxx = x + 0.5 + i * 2.75
        ax.add_patch(FancyBboxPatch((cxx, y + 3.2), 2.5, 0.95, boxstyle="round,pad=0.01,rounding_size=0.2",
                                    fc="#e0a020" if (on and foggy) else ("#3aa86a" if on else "#f3f4f6"), ec="#d7dde6", lw=2))
        ax.text(cxx + 1.25, y + 3.675, txt, ha="center", va="center", fontsize=19, fontweight="bold",
                color="white" if on else "#9aa5b8")
    lvl = cond_text.split("· ")[1].lower() if foggy else None
    bar_x, bar_w = x + 0.5, (CW - 1.0) / 3
    cols = {"hafif": "#f2d36b", "orta": "#f0a030", "yoğun": "#e05a4a"}
    for i, name in enumerate(("Hafif", "Orta", "Yoğun")):
        on = foggy and name.lower() == lvl
        ax.add_patch(Rectangle((bar_x + i * bar_w, y + 2.05), bar_w - 0.06, 0.55,
                               fc=cols[name.lower()] if on else "#eef0f4", ec="none"))
        ax.text(bar_x + i * bar_w + (bar_w - 0.06) / 2, y + 2.325, name, ha="center", va="center", fontsize=14,
                fontweight="bold", color="white" if on else "#b0b8c6")
    ax.text(x + CW / 2, y + 1.2, cond_text if foggy else "Temiz", ha="center", va="center", fontsize=25, fontweight="bold", color=NAVY)
    ax.text(x + CW / 2, y + 0.55, "iyileştirme: kapalı", ha="center", va="center", fontsize=13, color="#9aa5b8")

    # --- adım 6: çıktı etiketi (gerçek HUD, büyütülmüş)
    x, y = pos[5]
    ax.add_patch(FancyBboxPatch((x, y), CW, CH, boxstyle="round,pad=0.02,rounding_size=0.2", fc="white", ec=LIGHT, lw=2.2))
    ax.text(x + 0.45, y + CH - 0.5, "Çıktı etiketi", ha="left", va="center", fontsize=19, fontweight="bold", color=NAVY)
    hud_img = np.full((110, 760, 3), 70, np.uint8)
    draw_hud(hud_img, cond_text, cond_key, len(boxes), False, scale=5.2)
    ax.imshow(rgb(hud_img), extent=(x + 0.3, x + CW - 0.3, y + 3.0, y + 3.0 + (CW - 0.6) * 110 / 760), aspect="auto", zorder=3)
    ax.add_patch(Rectangle((x + 0.3, y + 3.0), CW - 0.6, (CW - 0.6) * 110 / 760, fill=False, ec="#b6bdc9", lw=1.2, zorder=4))
    ax.add_patch(Rectangle((x + 0.8, y + 1.5), 0.5, 0.5, fill=False, ec="#f6d400", lw=3))
    ax.text(x + 1.55, y + 1.75, "tespit edilen insan", ha="left", va="center", fontsize=14, color=GRAY)

    # --- oklar
    arrow((pos[0][0] + CW + 0.05, row_y[0] + CH / 2), (pos[1][0] - 0.05, row_y[0] + CH / 2))
    arrow((pos[1][0] + CW + 0.05, row_y[0] + CH / 2), (pos[2][0] - 0.05, row_y[0] + CH / 2))
    arrow((pos[3][0] + CW + 0.05, row_y[1] + CH / 2), (pos[4][0] - 0.05, row_y[1] + CH / 2))
    xs3, ys = pos[2][0] + CW / 2, row_y[0] - 0.03
    mid = row_y[1] + CH + (row_y[0] - row_y[1] - CH) / 2
    ax.plot([xs3, xs3], [ys, mid], color="#9aa5b8", lw=3.2, solid_capstyle="round")
    ax.plot([xs3, pos[3][0] + CW / 2], [mid, mid], color="#9aa5b8", lw=3.2, solid_capstyle="round")
    arrow((pos[3][0] + CW / 2, mid), (pos[3][0] + CW / 2, row_y[1] + CH + 0.03))
    ax.text(10, 0.05, a.model, ha="center", fontsize=12, color="#b0b8c6")
    fig.savefig(a.out, bbox_inches="tight", facecolor="white")
    print("Yazıldı:", a.out, "| tür:", cond_text, "| tespit:", len(boxes))


if __name__ == "__main__":
    main()
