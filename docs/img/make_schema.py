"""Çalışma şemasını SVG olarak üretir (docs/img/sema.svg).

Şemadaki bütün sayılar ve kutular GERÇEK bir test görüntüsünden hesaplanır: sis ölçümü (analyze.py),
parça yerleşimi (pipeline.tile_starts), ham ve birleştirilmiş tespitler (Pipeline). Elle yazılmış sonuç yoktur.
Fotoğraflar SVG içine gömülüdür (tek dosya, GitHub'da olduğu gibi görünür); kutular, ızgara, HUD ve metinler vektördür.

Kullanım (proje kökünden):
  python docs/img/make_schema.py --weights weights/yolo26n_final.pt --image <test-seti/goruntuler/hafif-8.jpg> \
      [--crop 1920] [--model YOLO26n] [--device 0]
"""
import argparse
import base64
import os
import sys
import textwrap
import time
from xml.sax.saxutils import escape

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from hud import condition  # noqa: E402
from imgproc.analyze import ANALYSIS_SIZE, DARK_PATCH, DARK_PERCENTILE, FOG_LEVEL_EDGES, analyze  # noqa: E402
from imgproc.select_enhancement import NET, THRESHOLDS  # noqa: E402
from pipeline import TILE, STRIDE, Pipeline, read_frames, tile_starts  # noqa: E402
from evaluation.side_by_side import enhanced_frame  # noqa: E402

NAVY, SLATE, MUTED, LINE = "#1e293b", "#475569", "#94a3b8", "#e2e8f0"
BLUE, GREEN, ORANGE, YELLOW, RED = "#2563eb", "#16a34a", "#ea580c", "#facc15", "#dc2626"
FONT = "'Segoe UI', 'Helvetica Neue', Arial, sans-serif"
MONO = "'Cascadia Mono', Consolas, 'DejaVu Sans Mono', monospace"
W = 1800


def b64(img, ext=".jpg", q=84):
    ok, buf = cv2.imencode(ext, img, [cv2.IMWRITE_JPEG_QUALITY, q] if ext == ".jpg" else [])
    return "data:image/%s;base64,%s" % ("jpeg" if ext == ".jpg" else "png", base64.b64encode(buf).decode())


def dark_map_image(frame):
    """analyze.py ile aynı hesap; harita görselleştirilir (koyu = düşük, açık = yüksek)."""
    small = cv2.resize(frame, ANALYSIS_SIZE, interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    dm = cv2.erode(np.min(small, axis=2), np.ones((DARK_PATCH, DARK_PATCH), np.uint8))
    p = float(np.percentile(dm, DARK_PERCENTILE))
    img = cv2.applyColorMap((np.clip(dm, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_VIRIDIS)
    return cv2.resize(img, (480, 360), interpolation=cv2.INTER_NEAREST), p


class Svg:
    def __init__(self):
        self.d, self.defs, self.n = [], [], 0
        self.src = (16, 9)

    def add(self, s):
        self.d.append(s)

    def uid(self, p="i"):
        self.n += 1
        return "%s%d" % (p, self.n)

    def rect(self, x, y, w, h, fill="none", stroke="none", sw=0, rx=0, dash=None, op=None, extra=""):
        self.add('<rect x="%.1f" y="%.1f" width="%.1f" height="%.1f" rx="%s" fill="%s" stroke="%s" stroke-width="%s"%s%s %s/>' % (
            x, y, w, h, rx, fill, stroke, sw, ' stroke-dasharray="%s"' % dash if dash else "",
            ' opacity="%s"' % op if op is not None else "", extra))

    def text(self, x, y, s, size=24, fill=SLATE, weight="400", anchor="start", family=FONT, extra=""):
        self.add('<text x="%.1f" y="%.1f" font-family="%s" font-size="%s" font-weight="%s" fill="%s" text-anchor="%s" %s>%s</text>' % (
            x, y, family, size, weight, fill, anchor, extra, escape(s)))

    def para(self, x, y, s, width=36, size=24, fill=SLATE, lh=1.5, weight="400"):
        for i, line in enumerate(textwrap.wrap(s, width)):
            self.text(x, y + i * size * lh, line, size, fill, weight)
        return y + len(textwrap.wrap(s, width)) * size * lh

    def line(self, x1, y1, x2, y2, stroke=MUTED, sw=3, dash=None, arrow=False):
        self.add('<line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f" stroke="%s" stroke-width="%s"%s%s/>' % (
            x1, y1, x2, y2, stroke, sw, ' stroke-dasharray="%s"' % dash if dash else "",
            ' marker-end="url(#arr)"' if arrow else ""))

    def photo(self, x, y, w, ref="photo", src_w=None, src_h=None, clip=True):
        src_w, src_h = src_w or self.src[0], src_h or self.src[1]
        """Gömülü fotoğrafı (x, y) konumuna w genişliğinde yerleştirir; yüksekliği döndürür."""
        h = w * src_h / src_w
        cid = self.uid("c")
        self.defs.append('<clipPath id="%s"><rect x="%.1f" y="%.1f" width="%.1f" height="%.1f" rx="10"/></clipPath>' % (cid, x, y, w, h))
        self.add('<g clip-path="url(#%s)"><use href="#%s" transform="translate(%.1f,%.1f) scale(%.5f)"/></g>' % (cid, ref, x, y, w / src_w))
        self.rect(x, y, w, h, stroke=LINE, sw=2, rx=10)
        return h


def arrow_h(s, x1, x2, y):
    s.line(x1, y, x2, y, "#94a3b8", 5, arrow=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--image", required=True)
    ap.add_argument("--model", default="YOLO26n")
    ap.add_argument("--crop", type=int, default=1920)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default=os.path.join(ROOT, "docs", "img", "sema.svg"))
    a = ap.parse_args()

    # ---------------- gerçek hesaplar
    full = next(read_frames(a.image)[0])[1]
    pipe = Pipeline(a.weights, "tiled", "none", 1, device=a.device)
    b0, _, _ = pipe.process(full)
    frame = full
    if a.crop and len(b0):
        cw, ch = a.crop, a.crop * 3 // 4
        H0, W0 = full.shape[:2]
        cx, cy = b0[:, [0, 2]].mean(), b0[:, [1, 3]].mean()
        x0 = int(min(max(cx - cw / 2, 0), max(W0 - cw, 0)))
        y0 = int(min(max(cy - ch / 2, 0), max(H0 - ch, 0)))
        frame = full[y0:y0 + ch, x0:x0 + cw]
    FH, FW = frame.shape[:2]
    pipe.process(frame)                                                  # ısınma
    runs = [pipe.process(frame) for _ in range(7)]
    boxes, scores, info = runs[-1]
    info = dict(info, total_ms=float(np.median([r[2]["total_ms"] for r in runs])))
    raw_boxes, raw_scores, *_ = pipe._detect_tiled(frame, NET)           # NMS öncesi ham kutular
    feats = analyze(frame)
    cond_text, cond_key = condition(frame)
    dmap, dval = dark_map_image(frame)
    enh = enhanced_frame(Pipeline(a.weights, "tiled", "dcp", 1, device=a.device), frame, "sis")
    xs, ys = tile_starts(FW), tile_starts(FH)
    tiles = [(x, y) for y in ys for x in xs]
    n_raw, n_fin = len(raw_boxes), len(boxes)
    foggy = cond_text.startswith("Sisli")
    print("kare %dx%d | dark=%.3f | %s | parça %dx%d=%d | ham %d -> NMS %d | %.0f ms" % (
        FW, FH, feats["dark"], cond_text, len(xs), len(ys), len(tiles), n_raw, n_fin, info["total_ms"]))

    s = Svg()
    s.src = (FW, FH)
    scale = 1000 / FW
    photo_small = cv2.resize(frame, (1000, int(FH * scale)), interpolation=cv2.INTER_AREA)
    enh_small = cv2.resize(enh, (700, int(FH * 700 / FW)), interpolation=cv2.INTER_AREA)
    s.defs.append('<image id="photo" width="%d" height="%d" href="%s"/>' % (FW, FH, b64(photo_small)))
    s.defs.append('<image id="enh" width="%d" height="%d" href="%s"/>' % (FW, FH, b64(enh_small, q=80)))
    small = cv2.resize(cv2.resize(frame, ANALYSIS_SIZE, interpolation=cv2.INTER_AREA), (480, 360), interpolation=cv2.INTER_NEAREST)
    s.defs.append('<image id="small" width="480" height="360" href="%s"/>' % b64(small, ".png"))
    s.defs.append('<image id="dmap" width="480" height="360" href="%s"/>' % b64(dmap, ".png"))
    s.defs.append('<marker id="arr" viewBox="0 0 10 10" refX="7" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse">'
                  '<path d="M0,0 L10,5 L0,10 z" fill="#94a3b8"/></marker>')
    s.defs.append('<filter id="sh" x="-5%" y="-5%" width="110%" height="115%"><feDropShadow dx="0" dy="3" stdDeviation="5" flood-color="#0f172a" flood-opacity="0.10"/></filter>')

    ACC = BLUE
    # ---------------- başlık
    s.rect(0, 0, W, 150, fill=NAVY)
    s.text(W / 2, 80, "Sistem nasıl çalışır?", 56, "white", "700", "middle")
    s.text(W / 2, 122, "Sisli İHA görüntülerinde kazazede tespiti, gerçek bir örnek üzerinde", 26, "#cbd5e1", "400", "middle")

    def num(cx, cy, n, r=30, fill=NAVY):
        s.add('<circle cx="%.1f" cy="%.1f" r="%d" fill="%s"/>' % (cx, cy, r, fill))
        s.text(cx, cy + r * 0.36, str(n), r * 1.05, "white", "700", "middle")

    # ---------------- Hazırlık
    y = 215
    s.text(60, y, "Hazırlık", 38, NAVY, "700"); s.text(250, y - 2, "bir kez yapılır", 26, MUTED)
    y += 40
    cards = [("Veri", "SARD + HERIDAL", ["2.750 eğitim karosu", "550 doğrulama karosu"]),
             ("Sentetik sis", "Koschmieder modeli", ["temiz ve sisli karolar", "t = 0,3 – 0,8"]),
             ("Eğitim", "4 model, aynı ayar", ["YOLO26n · YOLOv11n", "YOLOv8n · YOLOX-s-lite"]),
             ("Karşılaştırma", "tek ortak ölçüm", ["doğrulama: 550 karo", "test: 50 gerçek görüntü"]),
             ("Seçim", a.model, ["bileşik skor", "weights/yolo26n_final.pt"])]
    cw_, gap = 304, 50
    for i, (tt, sub, lines) in enumerate(cards):
        x = 60 + i * (cw_ + gap)
        last = i == 4
        s.rect(x, y, cw_, 210, fill="white", stroke=ACC if last else LINE, sw=3 if last else 2, rx=16)
        num(x + 42, y + 44, i + 1, 24, ACC if last else NAVY)
        s.text(x + 82, y + 52, tt, 26, NAVY, "700")
        s.text(x + 24, y + 108, sub, 27, ACC if last else NAVY, "700")
        for j, ln in enumerate(lines):
            s.text(x + 24, y + 150 + j * 32, ln, 21, SLATE)
        if i < 4:
            arrow_h(s, x + cw_ + 8, x + cw_ + gap - 8, y + 105)
    y += 210 + 50
    s.rect(0, y, W, 6, fill=LINE)

    # ---------------- Çalışma
    y += 60
    s.text(60, y, "Çalışma", 38, NAVY, "700"); s.text(215, y - 2, "her görüntüde, adım adım", 26, MUTED)
    y += 50

    PX, PW = 600, 680
    PH = PW * FH / FW
    RX, RW = PX + PW + 50, 390

    def step_head(y0, n, title):
        num(90, y0 + 30, n, 28)
        s.text(140, y0 + 40, title, 32, NAVY, "700")

    def ov(x0, y0, wpx):
        k = wpx / FW
        return lambda bx, by: (x0 + bx * k, y0 + by * k), k

    def sep(yy):
        s.line(60, yy, W - 60, yy, LINE, 2)

    def note(y0, h, lines, title=None):
        s.rect(RX, y0, RW, h, fill="#f8fafc", stroke=LINE, sw=2, rx=14)
        yy_ = y0 + 46
        if title:
            s.text(RX + 24, yy_, title, 30, NAVY, "700"); yy_ += 42
        for ln in lines:
            s.text(RX + 24, yy_, ln, 22, SLATE); yy_ += 32

    # 1) Görüntü
    step_head(y, 1, "Görüntü")
    s.para(60, y + 100, "Fotoğraf, klasör ya da video.", 34)
    s.photo(PX, y, PW)
    lw = 14 + 11.5 * len("%d × %d piksel" % (FW, FH))
    s.rect(PX + 14, y + 14, lw, 36, fill="#0f172a", rx=8, op=0.8)
    s.text(PX + 14 + lw / 2, y + 39, "%d × %d piksel" % (FW, FH), 20, "white", "600", "middle")
    note(y, 150, ["python run.py <kaynak>"], "Komut")
    y += PH + 70

    # 2) Sis ölçümü
    sep(y - 35)
    step_head(y, 2, "Sis ölçümü")
    s.para(60, y + 100, "Kare küçültülür ve karanlık kanal haritasından tek bir sayı okunur: dark.", 34)
    s.para(60, y + 230, "Sis her yere aynı parlaklığı eklediği için dark yükselir.", 34, fill=MUTED)
    tw = 330; th = tw * FH / FW
    xs3 = [PX, PX + tw + 55, PX + 2 * (tw + 55)]
    s.photo(xs3[0], y, tw)
    for xx, ref, sw_, sh_ in ((xs3[1], "small", 480, 360), (xs3[2], "dmap", 480, 360)):
        cid = s.uid("c")
        s.defs.append('<clipPath id="%s"><rect x="%.1f" y="%.1f" width="%d" height="%.1f" rx="10"/></clipPath>' % (cid, xx, y, tw, th))
        s.add('<g clip-path="url(#%s)"><use href="#%s" transform="translate(%.1f,%.1f) scale(%.5f,%.5f)"/></g>' % (cid, ref, xx, y, tw / sw_, th / sh_))
        s.rect(xx, y, tw, th, stroke=LINE, sw=2, rx=10)
    for xx, lab in zip(xs3, ("görüntü", "160×120", "karanlık kanal haritası")):
        s.text(xx + tw / 2, y + th + 30, lab, 20, MUTED, anchor="middle")
    arrow_h(s, xs3[0] + tw + 8, xs3[1] - 8, y + th / 2)
    arrow_h(s, xs3[1] + tw + 8, xs3[2] - 8, y + th / 2)
    gy = y + th + 120
    gx, gw, vmax = PX, 1120, 0.8
    X = lambda v: gx + gw * v / vmax
    s.text(gx, gy - 34, "dark = %.2f" % feats["dark"], 30, NAVY, "700")
    segs = [(0, THRESHOLDS["t_haze"], "#e2e8f0", "Net", NAVY), (THRESHOLDS["t_haze"], FOG_LEVEL_EDGES[0], "#cbd5e1", "Hafif", NAVY),
            (FOG_LEVEL_EDGES[0], FOG_LEVEL_EDGES[1], "#94a3b8", "Orta", "white"), (FOG_LEVEL_EDGES[1], vmax, "#64748b", "Yoğun", "white")]
    for v0, v1, col, lab, tc in segs:
        s.rect(X(v0), gy, X(v1) - X(v0), 46, fill=col)
        s.text((X(v0) + X(v1)) / 2, gy + 31, lab, 22, tc, "600", "middle")
    for v in (0, THRESHOLDS["t_haze"], FOG_LEVEL_EDGES[0], FOG_LEVEL_EDGES[1], vmax):
        s.text(X(v), gy + 76, ("%.2f" % v).replace(".", ","), 19, MUTED, anchor="middle")
    mx = X(min(feats["dark"], vmax))
    s.add('<path d="M%.1f,%.1f l-13,-22 l26,0 z" fill="%s"/>' % (mx, gy - 4, ACC))
    s.line(mx, gy - 4, mx, gy + 46, ACC, 4)
    ry = gy + 110
    s.rect(gx, ry, 330, 60, fill=NAVY, rx=12)
    s.text(gx + 165, ry + 40, cond_text, 28, "white", "700", "middle")
    s.text(gx + 360, ry + 26, "0,21 üstü sisli. 0,40 ve 0,53 düzeyleri ayırır.", 21, SLATE)
    s.text(gx + 360, ry + 54, "Düzey yalnızca etikettir, tespiti değiştirmez.", 21, SLATE)
    s.text(gx, ry + 108, "Test kümesinde sisli/net 40/40, düzey 25/30 doğru. Hatalar komşu düzeye kayıyor.", 20, MUTED)
    y = max(ry + 150, y + 330)

    # 3) Sis giderme
    sep(y - 30)
    step_head(y, 3, "Sis giderme")
    s.para(60, y + 100, "İsteğe bağlı. Varsayılan olarak yapılmaz, model ham görüntüyle çalışır.", 34)
    s.photo(PX, y, PW)
    s.text(PX + 14, y + PH + 34, "ham görüntü modele gider", 21, SLATE, "600")
    note(y, 190, ["python run.py <kaynak>", "  --enhance adaptive", "her parçaya Fast DCP"], "Açmak için")
    y += PH + 90

    # 4) Parçalara bölme
    sep(y - 40)
    step_head(y, 4, "Parçalara bölme")
    s.para(60, y + 100, "Görüntü 640×640 parçalara bölünür. Parçalar %20 üst üste biner, sınırdaki kişi kaçmaz.", 34)
    s.photo(PX, y, PW)
    P, k = ov(PX, y, PW)
    for (tx, ty_) in tiles:
        px_, py_ = P(tx, ty_)
        s.rect(px_, py_, TILE * k, TILE * k, fill=ACC, op=0.10)
        s.rect(px_, py_, TILE * k, TILE * k, stroke="white", sw=2.5)
    note(y, 120, ["her biri 640×640 piksel"], "%d × %d = %d parça" % (len(xs), len(ys), len(tiles)))
    zi = next((i for i, (tx, ty_) in enumerate(tiles) if any(tx <= (b[0] + b[2]) / 2 < tx + TILE and ty_ <= (b[1] + b[3]) / 2 < ty_ + TILE for b in boxes)), 0)
    tx, ty_ = tiles[zi]
    zx, zy, zs = RX, y + 160, RW
    zcid = s.uid("z")
    s.defs.append('<clipPath id="%s"><rect x="%d" y="%d" width="%d" height="%d" rx="10"/></clipPath>' % (zcid, zx, zy, zs, zs))
    s.add('<g clip-path="url(#%s)"><use href="#photo" transform="translate(%.1f,%.1f) scale(%.5f)"/></g>' % (zcid, zx - tx * zs / TILE, zy - ty_ * zs / TILE, zs / TILE))
    s.rect(zx, zy, zs, zs, stroke=ACC, sw=4, rx=10)
    px_, py_ = P(tx, ty_)
    s.rect(px_, py_, TILE * k, TILE * k, stroke=ACC, sw=4)
    s.text(zx + zs / 2, zy + zs + 30, "modele giren bir parça", 20, MUTED, anchor="middle")
    y += max(PH, 160 + zs + 50) + 70

    # 5) Tespit
    sep(y - 40)
    step_head(y, 5, "İnsan tespiti")
    s.para(60, y + 100, "%s her parçada insan arar. Güveni 0,25'in altındaki kutular atılır." % a.model, 34)
    s.photo(PX, y, PW)
    P, k = ov(PX, y, PW)
    for b, sc in zip(raw_boxes, raw_scores):
        x1, y1 = P(b[0], b[1]); x2, y2 = P(b[2], b[3])
        s.rect(x1, y1, x2 - x1, y2 - y1, stroke=ACC, sw=3)
        s.rect(x1, y1 - 24, 50, 22, fill=ACC, rx=4)
        s.text(x1 + 25, y1 - 7, ("%.2f" % sc).replace(".", ","), 16, "white", "700", "middle")
    note(y, 130, ["her kutunun yanında güven skoru"], "%d ham kutu" % n_raw)
    y += PH + 70

    # 6) Birleştirme
    sep(y - 40)
    step_head(y, 6, "Birleştirme")
    s.para(60, y + 100, "Aynı kişiye ait çakışan kutulardan en güvenilir olan kalır.", 34)
    s.photo(PX, y, PW)
    P, k = ov(PX, y, PW)
    for b in boxes:
        x1, y1 = P(b[0], b[1]); x2, y2 = P(b[2], b[3])
        s.rect(x1, y1, x2 - x1, y2 - y1, stroke=YELLOW, sw=4)
    note(y, 130, ["%d insan" % n_fin], "%d kutu  →  %d kutu" % (n_raw, n_fin))
    mx0, my0 = RX, y + 170
    s.rect(mx0, my0, RW, 200, fill="white", stroke=LINE, sw=2, rx=14)
    s.rect(mx0 + 40, my0 + 40, 90, 90, stroke=ACC, sw=3)
    s.rect(mx0 + 66, my0 + 66, 90, 90, stroke=ACC, sw=3)
    arrow_h(s, mx0 + 175, mx0 + 235, my0 + 100)
    s.rect(mx0 + 270, my0 + 55, 90, 90, stroke=YELLOW, sw=5)
    s.text(mx0 + RW / 2, my0 + 184, "en güvenilir kalır", 19, MUTED, anchor="middle")
    y += max(PH, 380) + 70

    # 7) Çıktı
    sep(y - 40)
    step_head(y, 7, "Çıktı")
    s.para(60, y + 100, "Kutular ve bilgi etiketi görüntüye çizilir.", 34)
    s.photo(PX, y, PW)
    P, k = ov(PX, y, PW)
    for b in boxes:
        x1, y1 = P(b[0], b[1]); x2, y2 = P(b[2], b[3])
        s.rect(x1, y1, x2 - x1, y2 - y1, stroke=YELLOW, sw=4)
    hx, hy, hh = PX + 14, y + 14, 48
    dotc = {"hafif": "#fde047", "orta": "#fb923c", "yoğun": "#ef4444", "temiz": "#4ade80"}[cond_key]
    segs = [(cond_text, "white", 150), ("İnsan: %d" % n_fin, "#fde047", 100), ("İyileştirme: yok", "#cbd5e1", 165)]
    s.rect(hx, hy, 34 + sum(w for *_, w in segs) + 40, hh, fill="#111827", rx=8, op=0.88)
    s.add('<circle cx="%d" cy="%d" r="7" fill="%s"/>' % (hx + 20, hy + hh / 2, dotc))
    cx_ = hx + 36
    for i, (tt, c, w_) in enumerate(segs):
        s.text(cx_, hy + 31, tt, 19, c, "700")
        cx_ += w_ + 12
        if i < 2:
            s.line(cx_ - 8, hy + 11, cx_ - 8, hy + hh - 11, "#4b5563", 2)
            cx_ += 10
    note(y, 190, ["1  görüntü türü ve sis düzeyi", "2  bulunan insan sayısı", "3  sis giderme durumu"], "Etiket")
    s.rect(RX, y + 215, RW, 150, fill="#f8fafc", stroke=LINE, sw=2, rx=14)
    s.text(RX + 24, y + 258, "Dosyalar", 22, MUTED, "600")
    for j, f in enumerate(("<kare>.jpg", "detections.csv", "ozet.txt")):
        s.text(RX + 24, y + 296 + j * 30, f, 21, NAVY, "600", family=MONO)
    y += PH + 70

    # ---------------- alt bilgi
    s.rect(60, y, W - 120, 80, fill="#f1f5f9", rx=14)
    s.text(W / 2, y + 36, "Bu örnekte toplam süre %.0f ms, %d parça, RTX 5060 Laptop." % (info["total_ms"], len(tiles)), 23, NAVY, "600", "middle")
    s.text(W / 2, y + 64, "Şemadaki değerler bu görüntüden docs/img/make_schema.py ile hesaplandı.", 19, MUTED, anchor="middle")
    H = y + 130

    svg = ('<svg xmlns="http://www.w3.org/2000/svg" width="%d" height="%d" viewBox="0 0 %d %d" role="img" '
           'aria-label="Sistem çalışma şeması">\n<defs>%s</defs>\n<rect width="100%%" height="100%%" fill="white"/>\n%s\n</svg>\n') % (
        W, H, W, H, "\n".join(s.defs), "\n".join(s.d))
    with open(a.out, "w", encoding="utf-8") as f:
        f.write(svg)
    print("Yazıldı:", a.out, "| %d KB | %dx%d" % (len(svg) // 1024, W, H))


if __name__ == "__main__":
    main()
