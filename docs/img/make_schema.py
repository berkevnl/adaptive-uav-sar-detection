"""Projenin genel çalışma şemasını çizer (docs/img/sema.png). Sunum ve README için.

Kullanım: python docs/img/make_schema.py [--model "YOLOv8n"] [--out docs/img/sema.png]
Teknik terim kullanmadan iki aşamayı gösterir: A) hazırlık (bir kez), B) çalışma (her görüntüde).
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

NAVY, BLUE, GREEN, ORANGE, GRAY = "#1f3a5f", "#2f6db5", "#2e8b57", "#e08a1e", "#6b7280"


def box(ax, x, y, w, h, title, sub="", color=BLUE, dashed=False, text="white", fs=13):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                fc="white" if dashed else color, ec=color, lw=2.2,
                                ls="--" if dashed else "-"))
    c = color if dashed else text
    ax.text(x + w / 2, y + h * (0.64 if sub else 0.5), title, ha="center", va="center",
            fontsize=fs, fontweight="bold", color=c, wrap=True)
    if sub:
        ax.text(x + w / 2, y + h * 0.28, sub, ha="center", va="center", fontsize=fs - 3.5, color=c)


def arrow(ax, x1, y1, x2, y2, color=NAVY, dashed=False):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=22, lw=2.4,
                                 color=color, ls="--" if dashed else "-"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="seçim sonrası belirlenir")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "sema.png"))
    a = ap.parse_args()

    fig, ax = plt.subplots(figsize=(16, 9), dpi=140)
    ax.set_xlim(0, 16); ax.set_ylim(0, 9); ax.axis("off")
    ax.text(8, 8.62, "Sis ve pus altında İHA görüntülerinden kazazede tespiti", ha="center",
            fontsize=21, fontweight="bold", color=NAVY)

    # ---- A) Hazırlık
    ax.text(0.4, 7.85, "A  HAZIRLIK  (bir kez yapılır)", fontsize=15, fontweight="bold", color=GRAY)
    w, h, y = 2.75, 1.45, 6.1
    xs = [0.4, 3.55, 6.7, 9.85, 13.0]
    box(ax, xs[0], y, w, h, "Gerçek İHA\ngörüntüleri", "SARD · HERIDAL", BLUE)
    box(ax, xs[1], y, w, h, "Yapay sis eklenir", "zor hava koşulu taklidi", BLUE)
    box(ax, xs[2], y, w, h, "4 model eğitilir", "YOLO26n · YOLOv11n\nYOLOv8n · YOLOX-s-lite", BLUE)
    box(ax, xs[3], y, w, h, "Karşılaştırma", "550 doğrulama karosu\n+ 50 gerçek test görüntüsü", BLUE)
    box(ax, xs[4], y, w - 0.15, h, "NİHAİ MODEL", a.model, GREEN)
    for i in range(4):
        arrow(ax, xs[i] + w + 0.03, y + h / 2, xs[i + 1] - 0.03, y + h / 2)

    # ---- B) Çalışma
    ax.plot([0.4, 15.6], [5.35, 5.35], color="#d1d5db", lw=1.5)
    ax.text(0.4, 4.85, "B  ÇALIŞMA  (her görüntüde)", fontsize=15, fontweight="bold", color=GRAY)
    y2 = 3.0
    box(ax, xs[0], y2, w, h, "İHA görüntüsü", "fotoğraf ya da video", NAVY)
    box(ax, xs[1], y2, w, h, "Parçalara bölünür", "küçük insanlar kaybolmasın\ndiye 640×640 parçalar", BLUE)
    box(ax, xs[2], y2, w, h, "Model her parçada\ninsan arar", "", GREEN)
    box(ax, xs[3], y2, w, h, "Sonuçlar birleşir", "aynı kişi iki kez\nsayılmaz", BLUE)
    box(ax, xs[4], y2, w - 0.15, h, "ÇIKTI", "kutulu görüntü\n+ insan sayısı", ORANGE)
    for i in range(4):
        arrow(ax, xs[i] + w + 0.03, y2 + h / 2, xs[i + 1] - 0.03, y2 + h / 2)
    arrow(ax, xs[4] + w / 2 - 0.1, y + 0.0, xs[2] + w / 2, y2 + h + 0.05, color=GREEN)  # nihai model -> model
    ax.text(12.9, 4.62, "nihai model burada kullanılır", fontsize=10.5, color=GREEN, ha="center")

    # ---- İsteğe bağlı iyileştirme: İHA görüntüsü ile "Parçalara bölünür" arasına girer
    box(ax, 0.4, 0.75, 6.0, 1.35, "İsteğe bağlı: sis giderme",
        "görüntü sisli mi? (hızlı ölçüm) → evet ise sis giderilir", ORANGE, dashed=True, fs=12.5)
    arrow(ax, xs[0] + w / 2, y2 - 0.03, xs[0] + w / 2, 2.12, color=ORANGE, dashed=True)
    arrow(ax, xs[1] + w / 2, 2.12, xs[1] + w / 2, y2 - 0.03, color=ORANGE, dashed=True)
    ax.text(6.9, 1.42, "Varsayılan: KAPALI.\nTestlerde ham görüntü daha iyi sonuç verdi,\nbu yüzden standart çalışma ham görüntüyle yapılır.",
            fontsize=11.5, color=GRAY, va="center")
    ax.text(0.4, 0.2, "Çıktı görüntüsünde sol üstte görüntü türü (ham / iyileştirilmiş), sağ üstte bulunan insan sayısı yazar.",
            fontsize=11, color=GRAY, style="italic")
    fig.savefig(a.out, bbox_inches="tight", facecolor="white")
    print("Yazıldı:", a.out)


if __name__ == "__main__":
    main()
