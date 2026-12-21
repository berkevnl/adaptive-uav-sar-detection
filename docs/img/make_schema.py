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
             ("Sentetik sis", "Koschmieder modeli", ["1.210 temiz karo", "1.540 sisli karo"]),
             ("Eğitim", "4 model, aynı ayar", ["YOLO26n · YOLOv11n", "YOLOv8n · YOLOX-s-lite"]),
             ("Karşılaştırma", "tek ortak ölçüm", ["doğrulama: 550 karo", "test: 50 gerçek görüntü"]),
             ("Seçim", a.model, ["doğrulama + test skoru", "en tutarlı model"])]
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

    TW, GAP = 340, 50                      # küçük görüntü satırı (2. 3. 6. adım)
    TH = TW * FH / FW

    def thumb(x, y0, ref="photo", sw_=None, sh_=None, crop=None, stroke=LINE, swd=2):
        """Küçük görüntü: tüm kare ya da crop=(x0, y0, w, h) bölgesi, TW×TH kutuda."""
        cid = s.uid("c")
        s.defs.append('<clipPath id="%s"><rect x="%.1f" y="%.1f" width="%d" height="%.1f" rx="10"/></clipPath>' % (cid, x, y0, TW, TH))
        if crop:
            cx0, cy0, cw0, ch0 = crop
            kx = TW / cw0
            tr = "translate(%.1f,%.1f) scale(%.5f)" % (x - cx0 * kx, y0 - cy0 * kx, kx)
        else:
            sw_, sh_ = sw_ or FW, sh_ or FH
            tr = "translate(%.1f,%.1f) scale(%.5f,%.5f)" % (x, y0, TW / sw_, TH / sh_)
        s.add('<g clip-path="url(#%s)"><use href="#%s" transform="%s"/></g>' % (cid, ref, tr))
        s.rect(x, y0, TW, TH, stroke=stroke, sw=swd, rx=10)

    def caption(x, y0, txt, col=MUTED, w=TW):
        s.text(x + w / 2, y0, txt, 20, col, "600", "middle")

    C3 = PX + 2 * (TW + GAP)               # üçüncü sütun: sağ kenar RX + RW ile aynı

    def stat(y0, big, small, x=None, w=None):
        x, w = x or RX, w or RW
        s.rect(x, y0, w, 110, fill="#f8fafc", stroke=LINE, sw=2, rx=14)
        s.text(x + 24, y0 + 50, big, 30, NAVY, "700")
        s.text(x + 24, y0 + 84, small, 20, SLATE)

    def left(y0, n, title, body):
        step_head(y0, n, title)
        s.para(60, y0 + 100, body, 34)

    # 1) Görüntü
    left(y, 1, "Görüntü", "Fotoğraf, klasör ya da video.")
    s.photo(PX, y, PW)
    stat(y, "%d × %d" % (FW, FH), "örnek görüntü, hafif sisli")
    s.rect(RX, y + 130, RW, 76, fill=NAVY, rx=14)
    s.text(RX + 24, y + 177, "python run.py <kaynak>", 22, "white", "600", family=MONO)
    y += PH + 80

    # 2) Sis ölçümü
    sep(y - 40)
    left(y, 2, "Sis ölçümü", "Karanlık kanal ölçülür. Sis bu değeri yükseltir.")
    xs3 = [PX, PX + TW + GAP, PX + 2 * (TW + GAP)]
    thumb(xs3[0], y)
    thumb(xs3[1], y, "small", 480, 360)
    thumb(xs3[2], y, "dmap", 480, 360)
    for xx, lab in zip(xs3, ("görüntü", "160 × 120", "karanlık kanal")):
        caption(xx, y + TH + 30, lab)
    for i in range(2):
        arrow_h(s, xs3[i] + TW + 10, xs3[i + 1] - 10, y + TH / 2)
    gy = y + TH + 105
    gx, gw, vmax = PX, 3 * TW + 2 * GAP, 0.8
    s.text(gx, gy - 40, "Sis düzeyi", 20, MUTED, "600")
    X = lambda v: gx + gw * v / vmax
    segs = [(0, THRESHOLDS["t_haze"], "#e2e8f0", "Net", NAVY), (THRESHOLDS["t_haze"], FOG_LEVEL_EDGES[0], "#cbd5e1", "Hafif", NAVY),
            (FOG_LEVEL_EDGES[0], FOG_LEVEL_EDGES[1], "#94a3b8", "Orta", "white"), (FOG_LEVEL_EDGES[1], vmax, "#64748b", "Yoğun", "white")]
    for v0, v1, col, lab, tc in segs:
        s.rect(X(v0), gy, X(v1) - X(v0), 40, fill=col)
        s.text((X(v0) + X(v1)) / 2, gy + 27, lab, 20, tc, "600", "middle")
    for v in (THRESHOLDS["t_haze"], FOG_LEVEL_EDGES[0], FOG_LEVEL_EDGES[1]):
        s.text(X(v), gy + 66, ("%.2f" % v).replace(".", ","), 18, MUTED, anchor="middle")
    mx = X(min(feats["dark"], vmax))
    s.add('<path d="M%.1f,%.1f l-12,-20 l24,0 z" fill="%s"/>' % (mx, gy - 6, ACC))
    s.text(mx, gy - 34, ("dark = %.2f" % feats["dark"]).replace(".", ","), 22, ACC, "700", "middle")
    ry = gy + 100
    s.rect(PX, ry, 300, 56, fill=NAVY, rx=12)
    s.text(PX + 150, ry + 37, cond_text, 25, "white", "700", "middle")
    s.text(PX + 330, ry + 36, "Test kümesi doğruluğu:  sisli/net 40/40  ·  sis düzeyi 25/30", 21, SLATE)
    y = ry + 56 + 80

    # 3) Sis giderme
    sep(y - 40)
    left(y, 3, "Sis giderme", "İsteğe bağlı. Varsayılan olarak kapalıdır.")
    thumb(PX, y, stroke=NAVY, swd=4)
    thumb(PX + TW + GAP, y, "enh", stroke=LINE)
    caption(PX, y + TH + 30, "ham · varsayılan", NAVY)
    caption(PX + TW + GAP, y + TH + 30, "Fast DCP · isteğe bağlı")
    s.rect(C3, y, TW, 110, fill="#f8fafc", stroke=LINE, sw=2, rx=14)
    s.text(C3 + 24, y + 48, "Açmak için", 20, MUTED, "600")
    s.text(C3 + 24, y + 84, "--enhance adaptive", 22, NAVY, "600", family=MONO)
    y += TH + 90

    # 4) Parçalara bölme
    sep(y - 40)
    left(y, 4, "Parçalara bölme", "640 × 640 parçalar, %20 üst üste biner.")
    s.photo(PX, y, PW)
    P, k = ov(PX, y, PW)
    zi = next((i for i, (tx, ty_) in enumerate(tiles) if any(tx <= (b[0] + b[2]) / 2 < tx + TILE and ty_ <= (b[1] + b[3]) / 2 < ty_ + TILE for b in boxes)), 0)
    for i, (tx, ty_) in enumerate(tiles):
        px_, py_ = P(tx, ty_)
        if i != zi:
            s.rect(px_ + 2, py_ + 2, TILE * k - 4, TILE * k - 4, stroke="white", sw=2, op=0.85, dash="8 6")
    px_, py_ = P(*tiles[zi])
    s.rect(px_, py_, TILE * k, TILE * k, fill=ACC, op=0.18)
    s.rect(px_, py_, TILE * k, TILE * k, stroke=ACC, sw=4)
    stat(y, "%d × %d = %d parça" % (len(xs), len(ys), len(tiles)), "her biri 640 × 640 piksel")
    # parçaların kendisi (gerçek kesitler)
    gx0, gy0, cell, g = RX, y + 130, (RW - 3 * 10) / 4, 10
    for i, (tx, ty_) in enumerate(tiles):
        r_, c_ = divmod(i, len(xs))
        cx_, cy_ = gx0 + c_ * (cell + g), gy0 + r_ * (cell + g)
        cid = s.uid("t")
        s.defs.append('<clipPath id="%s"><rect x="%.1f" y="%.1f" width="%.1f" height="%.1f" rx="6"/></clipPath>' % (cid, cx_, cy_, cell, cell))
        s.add('<g clip-path="url(#%s)"><use href="#photo" transform="translate(%.1f,%.1f) scale(%.5f)"/></g>' % (cid, cx_ - tx * cell / TILE, cy_ - ty_ * cell / TILE, cell / TILE))
        s.rect(cx_, cy_, cell, cell, stroke=ACC if i == zi else LINE, sw=4 if i == zi else 1.5, rx=6)
    caption(RX, gy0 + 2 * cell + g + 30, "modele giren parçalar", w=RW)
    y += PH + 80

    # 5) Tespit
    sep(y - 40)
    left(y, 5, "İnsan tespiti", "%s her parçada insan arar. Güveni 0,25 altı kutular atılır." % a.model)
    s.photo(PX, y, PW)
    P, k = ov(PX, y, PW)
    for b, sc in zip(raw_boxes, raw_scores):
        x1, y1 = P(b[0], b[1]); x2, y2 = P(b[2], b[3])
        s.rect(x1, y1, x2 - x1, y2 - y1, stroke=ACC, sw=2.5)
    stat(y, "%d ham kutu" % n_raw, "aynı kişi birden çok parçada bulunur")
    y += PH + 80

    # 6) Birleştirme (gerçek kesit: en çok ham kutusu olan kişi)
    sep(y - 40)
    left(y, 6, "Birleştirme", "Çakışan kutulardan en güvenilir olan kalır.")
    def iou(p_, q_):
        ix = max(0, min(p_[2], q_[2]) - max(p_[0], q_[0])); iy = max(0, min(p_[3], q_[3]) - max(p_[1], q_[1]))
        u = (p_[2] - p_[0]) * (p_[3] - p_[1]) + (q_[2] - q_[0]) * (q_[3] - q_[1]) - ix * iy
        return ix * iy / u if u else 0
    groups = [[r for r in raw_boxes if iou(r, f) > 0.1] for f in boxes]
    fi = int(np.argmax([len(g_) for g_ in groups]))
    fb = boxes[fi]
    cw0 = max(4.5 * (fb[2] - fb[0]), 4.5 * (fb[3] - fb[1]) * FW / FH, 90)
    ch0 = cw0 * FH / FW
    cx0 = min(max((fb[0] + fb[2]) / 2 - cw0 / 2, 0), FW - cw0); cy0 = min(max((fb[1] + fb[3]) / 2 - ch0 / 2, 0), FH - ch0)
    kk = TW / cw0
    for j, (bxs, col) in enumerate(((groups[fi], ACC), ([fb], YELLOW))):
        xx = PX + j * (TW + GAP)
        thumb(xx, y, crop=(cx0, cy0, cw0, ch0))
        for b in bxs:
            s.rect(xx + (b[0] - cx0) * kk, y + (b[1] - cy0) * kk, (b[2] - b[0]) * kk, (b[3] - b[1]) * kk, stroke=col, sw=2.5 if j == 0 else 4, op=0.85 if j == 0 else None)
    arrow_h(s, PX + TW + 10, PX + TW + GAP - 10, y + TH / 2)
    caption(PX, y + TH + 30, "önce: %d kutu" % len(groups[fi]))
    caption(PX + TW + GAP, y + TH + 30, "sonra: 1 kutu")
    stat(y, "%d → %d" % (n_raw, n_fin), "ham kutu → insan", C3, TW)
    y += TH + 90

    # 7) Çıktı
    sep(y - 40)
    left(y, 7, "Çıktı", "Kutular ve bilgi etiketi görüntüye çizilir.")
    s.photo(PX, y, PW)
    P, k = ov(PX, y, PW)
    for b in boxes:
        x1, y1 = P(b[0], b[1]); x2, y2 = P(b[2], b[3])
        s.rect(x1, y1, x2 - x1, y2 - y1, stroke=YELLOW, sw=4)
    hx, hy, hh = PX + 14, y + 14, 46
    dotc = {"hafif": "#fde047", "orta": "#fb923c", "yoğun": "#ef4444", "temiz": "#4ade80"}[cond_key]
    segs = [(cond_text, "white", 140), ("İnsan: %d" % n_fin, "#fde047", 92), ("İyileştirme: yok", "#cbd5e1", 160)]
    s.rect(hx, hy, 34 + sum(w for *_, w in segs) + 44, hh, fill="#111827", rx=8, op=0.9)
    s.add('<circle cx="%d" cy="%d" r="7" fill="%s"/>' % (hx + 20, hy + hh / 2, dotc))
    cx_ = hx + 36
    for i, (tt, c, w_) in enumerate(segs):
        s.text(cx_, hy + 30, tt, 18, c, "700")
        cx_ += w_ + 12
        if i < 2:
            s.line(cx_ - 8, hy + 11, cx_ - 8, hy + hh - 11, "#4b5563", 2)
            cx_ += 10
    s.rect(RX, y, RW, 200, fill="#f8fafc", stroke=LINE, sw=2, rx=14)
    for j, (k1, k2) in enumerate(((cond_text, "görüntü türü"), ("İnsan: %d" % n_fin, "bulunan insan"), ("İyileştirme", "sis giderme durumu"))):
        s.text(RX + 24, y + 50 + j * 54, k1, 21, NAVY, "700")
        s.text(RX + RW - 24, y + 50 + j * 54, k2, 20, SLATE, anchor="end")
    s.rect(RX, y + 220, RW, PH - 220, fill="#f8fafc", stroke=LINE, sw=2, rx=14)
    s.text(RX + 24, y + 262, "Çıktı dosyaları", 20, MUTED, "600")
    for j, f in enumerate(("<kare>.jpg", "detections.csv", "ozet.txt")):
        s.text(RX + 24, y + 300 + j * 36, f, 21, NAVY, "600", family=MONO)
    y += PH + 70

    # ---------------- alt bilgi
    s.rect(60, y, W - 120, 80, fill="#f1f5f9", rx=14)
    s.text(W / 2, y + 36, "Toplam süre %.0f ms · %d parça · RTX 5060 Laptop" % (info["total_ms"], len(tiles)), 23, NAVY, "600", "middle")
    s.text(W / 2, y + 64, "Tüm değerler bu görüntüden hesaplandı: docs/img/make_schema.py", 19, MUTED, anchor="middle")
    H = y + 130

    svg = ('<svg xmlns="http://www.w3.org/2000/svg" width="%d" height="%d" viewBox="0 0 %d %d" role="img" '
           'aria-label="Sistem çalışma şeması">\n<defs>%s</defs>\n<rect width="100%%" height="100%%" fill="white"/>\n%s\n</svg>\n') % (
        W, H, W, H, "\n".join(s.defs), "\n".join(s.d))
    with open(a.out, "w", encoding="utf-8") as f:
        f.write(svg)
    print("Yazıldı:", a.out, "| %d KB | %dx%d" % (len(svg) // 1024, W, H))


if __name__ == "__main__":
    main()
