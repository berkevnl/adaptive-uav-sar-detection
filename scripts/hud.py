"""Çıktı görüntülerine HUD (bilgi şeridi) ve tespit kutularını çizer.

Şerit görüntünün üstüne yarı saydam biçimde biner:
  sol üst  = görüntü türü (HAM ya da İYİLEŞTİRİLMİŞ + yöntem + koşul)
  sağ üst  = bulunan insan sayısı

Türkçe karakterler için TrueType yazı tipi gerekir (Arial / Segoe UI / DejaVu aranır);
bulunamazsa ASCII'ye çevrilmiş metinle OpenCV yazı tipine düşer.
"""
import os

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

BOX_COLOR = (0, 255, 255)      # BGR: sarı, tespit kutusu
GT_COLOR = (0, 200, 0)         # BGR: yeşil, gerçek etiket
KIND_COLORS = {"ham": (190, 140, 40), "iyilestirilmis": (60, 160, 60)}  # RGB: şerit rozeti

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


def kind_label(info):
    """info['methods'] içinden görüntü türü: (metin, 'ham' | 'iyilestirilmis')."""
    used = [m for m in (info.get("methods") or {}) if m != "yok"]
    if not used:
        return "HAM GÖRÜNTÜ", "ham"
    names = {"fast_dcp": "Fast DCP", "lab_clahe": "LAB-CLAHE"}
    return "İYİLEŞTİRİLMİŞ · " + ", ".join(names.get(m, m) for m in used), "iyilestirilmis"


def draw_boxes(img, boxes, color=BOX_COLOR, thickness=None):
    th = thickness or max(2, round(min(img.shape[:2]) / 400))
    for x1, y1, x2, y2 in boxes:
        cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), color, th)


def draw_hud(img, left_text, kind, count, right_label="İNSAN"):
    """img üzerine HUD şeridini çizer (yerinde). kind: 'ham' ya da 'iyilestirilmis'."""
    H, W = img.shape[:2]
    bar_h = max(44, int(H * 0.06))
    size = int(bar_h * 0.52)
    font = _font(size)
    right_text = "%s: %d" % (right_label, count)

    overlay = img[:bar_h].copy()
    img[:bar_h] = (overlay * 0.35 + np.array([20, 20, 20]) * 0.65).astype(np.uint8)

    pil = Image.fromarray(cv2.cvtColor(img[:bar_h], cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(pil)
    pad = int(bar_h * 0.25)
    if font is None:   # yazı tipi yok: ASCII yedeği
        cv2.putText(img, left_text.translate(_TR), (pad, int(bar_h * 0.68)), cv2.FONT_HERSHEY_SIMPLEX,
                    bar_h / 60, (255, 255, 255), 2, cv2.LINE_AA)
        txt = right_text.translate(_TR)
        w = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, bar_h / 60, 2)[0][0]
        cv2.putText(img, txt, (W - w - pad, int(bar_h * 0.68)), cv2.FONT_HERSHEY_SIMPLEX,
                    bar_h / 60, (0, 255, 255), 2, cv2.LINE_AA)
        return img
    # sol: rozet (tür rengi) + metin
    lw = d.textlength(left_text, font=font)
    d.rounded_rectangle([pad, pad * 0.6, pad * 2.2 + lw, bar_h - pad * 0.6], radius=bar_h // 4,
                        fill=KIND_COLORS[kind])
    d.text((pad * 1.6, bar_h / 2), left_text, font=font, fill=(255, 255, 255), anchor="lm")
    # sağ: insan sayısı
    rw = d.textlength(right_text, font=font)
    d.rounded_rectangle([W - rw - pad * 2.6, pad * 0.6, W - pad, bar_h - pad * 0.6], radius=bar_h // 4,
                        fill=(0, 0, 0))
    d.text((W - rw - pad * 1.8, bar_h / 2), right_text, font=font, fill=(255, 230, 0), anchor="lm")
    img[:bar_h] = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
    return img


def annotate(frame, boxes, info, gt=None, left_text=None, kind=None):
    """Kutuları ve HUD'u çizilmiş kopya döndürür. left_text/kind verilmezse info'dan türetilir."""
    out = frame.copy()
    if gt is not None and len(gt):
        draw_boxes(out, gt, GT_COLOR)
    draw_boxes(out, boxes)
    if left_text is None:
        left_text, kind = kind_label(info)
    return draw_hud(out, left_text, kind, len(boxes))
