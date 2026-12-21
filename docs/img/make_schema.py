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
    cond_text, _ = condition(frame)

    # ---- adım görüntüleri
    s1 = small(frame)
    s3 = small(tiles_overlay(frame))
    s4 = tiles_overlay(frame, alpha=0.8)
    draw_boxes(s4, boxes, (0, 255, 255), thickness=max(8, frame.shape[1] // 160))
    s4 = small(s4)
    s5 = small(annotate(frame, boxes, info, hud_scale=2.3))

    from matplotlib.patches import Polygon
    fig, ax = plt.subplots(figsize=(20, 13.6), dpi=110)
    ax.set_xlim(0, 20); ax.set_ylim(0, 13.6); ax.axis("off")
    ax.text(10, 13.15, "Çalışma mantığı: İHA görüntüsünden kazazede tespiti", ha="center",
            fontsize=26, fontweight="bold", color=NAVY)

    CW, CH = 6.0, 5.7
    row_y = (7.0, 0.7)                       # üst ve alt satırın kart tabanı
    col_x = (0.3, 7.0, 13.7)

    def card(x, y, n, title, color):
        ax.add_patch(FancyBboxPatch((x, y), CW, CH, boxstyle="round,pad=0.02,rounding_size=0.2",
                                    fc="white", ec=color, lw=3))
        ax.add_patch(plt.Circle((x + 0.55, y + CH - 0.55), 0.36, color=color))
        ax.text(x + 0.55, y + CH - 0.57, n, ha="center", va="center", color="white", fontsize=20, fontweight="bold")
        ax.text(x + 1.1, y + CH - 0.55, title, ha="left", va="center", fontsize=19, fontweight="bold", color=color)

    def caption(x, y, text):
        ax.text(x + CW / 2, y + 0.55, text, ha="center", va="center", fontsize=14.5, color=GRAY, linespacing=1.4)

    def thumb(img, x, y):
        """Küçük resim: kartın başlık ile açıklama arasındaki boşluğa sığar, ortalanır."""
        asp = img.shape[0] / img.shape[1]
        w = min(CW - 0.6, 3.55 / asp)
        h = w * asp
        x0 = x + (CW - w) / 2
        y0_ = y + 1.1 + (3.55 - h) / 2
        ax.imshow(rgb(img), extent=(x0, x0 + w, y0_, y0_ + h), aspect="auto", zorder=3)
        ax.add_patch(Rectangle((x0, y0_), w, h, fill=False, ec="#9ca3af", lw=1.2, zorder=4))

    def arrow(p1, p2, color=NAVY):
        ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle="-|>", mutation_scale=34, lw=4, color=color))

    # --- adım 1, 2, 3 (üst satır), 4, 5 (alt satır)
    pos = [(col_x[0], row_y[0]), (col_x[1], row_y[0]), (col_x[2], row_y[0]), (col_x[0], row_y[1]), (col_x[1], row_y[1])]
    card(*pos[0], "1", "İHA görüntüsü", NAVY);          thumb(s1, *pos[0]); caption(*pos[0], "fotoğraf ya da video karesi")
    card(*pos[1], "2", "Durum ölçülür", BLUE)
    card(*pos[2], "3", "Parçalara bölünür", BLUE);      thumb(s3, *pos[2]); caption(*pos[2], "küçük insanlar kaybolmasın diye\ngörüntü küçük parçalara ayrılır")
    card(*pos[3], "4", "Model insan arar", GREEN);      thumb(s4, *pos[3]); caption(*pos[3], "her parçada ayrı ayrı aranır")
    card(*pos[4], "5", "Sonuç", ORANGE);                thumb(s5, *pos[4]); caption(*pos[4], "parçalar birleşir, aynı kişi iki kez sayılmaz;\nkutular ve bilgi etiketi çizilir")

    # --- adım 2 içeriği: durum çipleri, sis düzeyi, isteğe bağlı sis giderme
    x, y = pos[1]
    chips = [("Temiz", "#3aa86a"), ("Sisli", "#e0a020"), ("Karanlık", "#5a78e0")]
    active = 0 if cond_text.startswith("Temiz") else (1 if cond_text.startswith("Sisli") else 2)
    for i, (txt, col) in enumerate(chips):
        on = i == active
        cxx = x + 0.35 + i * 1.8
        ax.add_patch(FancyBboxPatch((cxx, y + 3.35), 1.65, 0.75, boxstyle="round,pad=0.01,rounding_size=0.15",
                                    fc=col if on else "#f3f4f6", ec=col, lw=2.5))
        ax.text(cxx + 0.825, y + 3.725, txt, ha="center", va="center", fontsize=15, fontweight="bold",
                color="white" if on else GRAY)
    ax.text(x + CW / 2, y + 2.8, "→ " + cond_text, ha="center", va="center", fontsize=22, fontweight="bold", color=NAVY)
    if cond_text.startswith("Sisli"):
        lvl = cond_text.split("· ")[1].lower()
        ax.text(x + 0.35, y + 2.25, "sis yoğunluğu:", ha="left", va="center", fontsize=13, color=GRAY)
        for i, name in enumerate(("Hafif", "Orta", "Yoğun")):
            on = name.lower() == lvl.replace("yoğun", "yoğun")
            ax.add_patch(Rectangle((x + 2.35 + i * 1.15, y + 2.08), 1.1, 0.36, fc="#e0a020" if on else "#f3f4f6", ec="#e0a020", lw=1.5))
            ax.text(x + 2.35 + i * 1.15 + 0.55, y + 2.26, name, ha="center", va="center", fontsize=11.5,
                    color="white" if on else GRAY, fontweight="bold")
    ax.add_patch(FancyBboxPatch((x + 0.35, y + 0.95), CW - 0.7, 0.95, boxstyle="round,pad=0.01,rounding_size=0.15",
                                fc="white", ec=ORANGE, lw=2.5, ls="--"))
    ax.text(x + CW / 2, y + 1.62, "İsteğe bağlı: sis giderme", ha="center", va="center", fontsize=14.5, fontweight="bold", color=ORANGE)
    ax.text(x + CW / 2, y + 1.2, "varsayılan: KAPALI (ham görüntü kullanılır)", ha="center", va="center", fontsize=12.5, color=ORANGE)
    caption(x, y, "net mi, sisli mi, karanlık mı?\n(yaklaşık 1 milisaniye)")

    # --- oklar
    arrow((pos[0][0] + CW + 0.05, row_y[0] + CH / 2), (pos[1][0] - 0.05, row_y[0] + CH / 2))
    arrow((pos[1][0] + CW + 0.05, row_y[0] + CH / 2), (pos[2][0] - 0.05, row_y[0] + CH / 2))
    arrow((pos[3][0] + CW + 0.05, row_y[1] + CH / 2), (pos[4][0] - 0.05, row_y[1] + CH / 2))
    # 3 -> 4: üst satırın sonundan alt satırın başına dirsekli ok
    xs3, ys = pos[2][0] + CW / 2, row_y[0] - 0.05
    ax.plot([xs3, xs3], [ys, 6.75], color=NAVY, lw=4, solid_capstyle="round")
    ax.plot([xs3, pos[3][0] + CW / 2], [6.75, 6.75], color=NAVY, lw=4, solid_capstyle="round")
    arrow((pos[3][0] + CW / 2, 6.75), (pos[3][0] + CW / 2, row_y[1] + CH + 0.05))

    # --- sağ alt: not kartı
    nx, ny = col_x[2], row_y[1]
    ax.add_patch(FancyBboxPatch((nx, ny), CW, CH, boxstyle="round,pad=0.02,rounding_size=0.2", fc="#f9fafb", ec="#9ca3af", lw=2.5))
    ax.text(nx + 0.4, ny + CH - 0.55, "Çıktıyı nasıl okurum?", ha="left", va="center", fontsize=19, fontweight="bold", color=NAVY)
    notes = [
        ("Sarı kutu", "model bir insan buldu"),
        ("Sol üst etiket", "görüntü türü (temiz / sisli: hafif, orta, yoğun),\nbulunan insan sayısı, iyileştirme var mı"),
        ("Parçalar", "%20 üst üste biner; iki parçanın sınırındaki\nkişi kaçmaz"),
        ("Model", (a.model or "nihai model") + ": aynı veriyle eğitilen 4 adaydan seçildi"),
    ]
    yy = ny + CH - 1.45
    for head, body in notes:
        ax.text(nx + 0.4, yy, head, ha="left", va="top", fontsize=14.5, fontweight="bold", color=BLUE)
        ax.text(nx + 0.4, yy - 0.42, body, ha="left", va="top", fontsize=12.5, color=GRAY, linespacing=1.35)
        yy -= 1.2 if "\n" in body else 0.95
    fig.savefig(a.out, bbox_inches="tight", facecolor="white")
    print("Yazıldı:", a.out, "| tür:", cond_text, "| tespit:", len(boxes))


if __name__ == "__main__":
    main()
