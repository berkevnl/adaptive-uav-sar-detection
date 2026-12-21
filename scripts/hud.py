"""Çıktı görüntülerine kompakt bir HUD ve tespit kutularını çizer.

HUD sol üstte, tek satırlık küçük bir etikettir:
    ● Sisli · Orta  │  İnsan: 3  │  İyileştirme: yok
  görüntü türü (temiz / sisli: hafif, orta, yoğun / karanlık) · bulunan insan sayısı · iyileştirme var/yok

Görüntü türü ve sis düzeyi, ORİJİNAL karenin hızlı analizinden (imgproc.analyze) çıkarılır; sağ panelde
iyileştirilmiş kare gösterilse bile tür orijinale aittir.

Türkçe karakterler için TrueType yazı tipi gerekir (Segoe UI / Arial / DejaVu aranır);
bulunamazsa ASCII'ye çevrilmiş metinle OpenCV yazı tipine düşer.
"""
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from imgproc.analyze import analyze, fog_level
from imgproc.select_enhancement import DARK, HAZE, classify_frame

BOX_COLOR = (0, 255, 255)      # BGR: sarı, tespit kutusu
GT_COLOR = (0, 200, 0)         # BGR: yeşil, gerçek etiket
DOT = {"temiz": (80, 200, 120), "hafif": (255, 220, 80), "orta": (255, 150, 40),
       "yoğun": (235, 60, 60), "karanlık": (110, 150, 255)}   # RGB: tür noktası

_FONT_FILES = ("segoeuib.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf",
               "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
               "/Library/Fonts/Arial Bold.ttf")
_TR = str.maketrans("İıŞşĞğÜüÖöÇç", "IiSsGgUuOoCc")


def _font(size):
    for f in _FONT_FILES:
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            continue
    return None


def condition(frame):
    """Orijinal karenin türü: ('Temiz', 'temiz') | ('Sisli · Orta', 'orta') | ('Karanlık', 'karanlık')."""
    feats = analyze(frame)
    cls = classify_frame(feats)
    if cls == HAZE:
        lvl = fog_level(feats["dark"])
        return "Sisli · " + lvl.capitalize(), lvl
    if cls == DARK:
        return "Karanlık", "karanlık"
    return "Temiz", "temiz"


def draw_boxes(img, boxes, color=BOX_COLOR, thickness=None):
    th = thickness or max(2, round(min(img.shape[:2]) / 400))
    for x1, y1, x2, y2 in boxes:
        cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), color, th)


def draw_hud(img, cond_text, cond_key, count, enhanced, scale=1.0):
    """Kompakt HUD'u img üzerine çizer (yerinde). enhanced: iyileştirme uygulandı mı."""
    H, W = img.shape[:2]
    size = max(16, int(0.027 * scale * min(H, 0.75 * W)))
    font = _font(size)
    enh_text = "İyileştirme: " + ("var" if enhanced else "yok")
    segs = [cond_text, "İnsan: %d" % count, enh_text]
    if font is None:   # yazı tipi yok: ASCII yedeği, düz metin
        txt = "  |  ".join(segs).translate(_TR)
        scale = size / 30
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
        m = size // 3
        cv2.rectangle(img, (m, m), (m + tw + 2 * m, m + th + 2 * m), (30, 30, 30), -1)
        cv2.putText(img, txt, (2 * m, m + th + m // 2), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 2, cv2.LINE_AA)
        return img

    m = size // 2                     # kenar boşluğu
    pad = int(size * 0.45)            # etiket iç boşluğu
    dot = int(size * 0.62)
    gap = int(size * 0.9)             # bölümler arası boşluk (ayırıcı çizgi ortada)
    meas = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    widths = [meas.textlength(s, font=font) for s in segs]
    total = pad * 2 + dot + size * 0.35 + sum(widths) + gap * 2 * 2
    h = int(size * 1.55)
    x0, y0, x1, y1 = m, m, int(m + total), m + h
    x1, y1 = min(x1, W - 1), min(y1, H - 1)

    # yarı saydam koyu zemin: yalnızca etiketin bulunduğu bölge işlenir
    region = img[y0:y1, x0:x1].astype(np.float32)
    img[y0:y1, x0:x1] = (region * 0.25 + 18 * 0.75).astype(np.uint8)
    pil = Image.fromarray(cv2.cvtColor(img[y0:y1, x0:x1], cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(pil)
    cy = (y1 - y0) / 2
    x = pad
    d.ellipse([x, cy - dot / 2, x + dot, cy + dot / 2], fill=DOT[cond_key])
    x += dot + size * 0.35
    colors = [(255, 255, 255), (255, 230, 0), (140, 230, 150) if enhanced else (190, 190, 190)]
    for i, (s, w_) in enumerate(zip(segs, widths)):
        d.text((x, cy), s, font=font, fill=colors[i], anchor="lm")
        x += w_ + gap
        if i < 2:
            d.line([(x - gap / 2, cy - size * 0.5), (x - gap / 2, cy + size * 0.5)], fill=(120, 120, 120), width=max(1, size // 14))
            x += gap
    img[y0:y1, x0:x1] = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
    return img


def annotate(frame, boxes, info, gt=None, analysis_frame=None, enhanced=None, hud_scale=1.0):
    """Kutuları ve HUD'u çizilmiş kopya döndürür.

    frame          : gösterilecek kare (ham ya da iyileştirilmiş)
    analysis_frame : türü belirlenecek ORİJİNAL kare (verilmezse frame)
    enhanced       : iyileştirme uygulandı mı (verilmezse info['methods']'tan: 'yok' dışında yöntem var mı)
    hud_scale      : HUD boyut çarpanı (küçük resimlerde okunaklı olsun diye büyütmek için)
    """
    out = frame.copy()
    if gt is not None and len(gt):
        draw_boxes(out, gt, GT_COLOR)
    draw_boxes(out, boxes)
    if enhanced is None:
        enhanced = any(m != "yok" for m in (info.get("methods") or {}))
    text, key = condition(analysis_frame if analysis_frame is not None else frame)
    return draw_hud(out, text, key, len(boxes), enhanced, hud_scale)
