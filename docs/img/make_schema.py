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
    boxes, scores, info = pipe.process(frame)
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
    s.defs.append('<image id="dmap" width="480" height="360" href="%s"/>' % b64(dmap, ".png"))
    s.defs.append('<marker id="arr" viewBox="0 0 10 10" refX="7" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse">'
                  '<path d="M0,0 L10,5 L0,10 z" fill="#94a3b8"/></marker>')
    s.defs.append('<filter id="sh" x="-5%" y="-5%" width="110%" height="115%"><feDropShadow dx="0" dy="3" stdDeviation="5" flood-color="#0f172a" flood-opacity="0.10"/></filter>')

    # ---------------- başlık
    s.rect(0, 0, W, 170, fill=NAVY)
    s.text(W / 2, 85, "Sistem nasıl çalışır?", 58, "white", "700", "middle")
    s.text(W / 2, 135, "Sisli İHA görüntülerinde kazazede tespiti · adım adım, gerçek bir örnek üzerinde", 28, "#cbd5e1", "400", "middle")

    # ---------------- A) Hazırlık
    y = 230
    s.text(60, y, "A", 40, BLUE, "800"); s.text(110, y, "Hazırlık · bir kez yapılır", 36, NAVY, "700")
    y += 40
    cards = [
        ("Veri", "SARD + HERIDAL", ["640×640 karolar", "2.750 eğitim", "550 doğrulama"], BLUE),
        ("Sentetik sis", "Koschmieder modeli", ["I = J·t + A·(1−t)", "t = 0,3–0,8", "1.210 temiz · 1.540 sisli"], BLUE),
        ("4 model eğitimi", "aynı veri, aynı ayar", ["YOLO26n · YOLOv11n", "YOLOv8n · YOLOX-s-lite", "100 epoch · tohum 42"], BLUE),
        ("Karşılaştırma", "tek ortak değerlendirici", ["doğrulama: 550 karo", "test: 50 gerçek görüntü", "mAP50 · recall · F1"], BLUE),
        ("Seçim", a.model, ["bileşik skor + bootstrap", "eşitlik bozucu kural", "weights/yolo26n_final.pt"], GREEN),
    ]
    cw_, gap = 304, 50
    for i, (t, sub, lines, col) in enumerate(cards):
        x = 60 + i * (cw_ + gap)
        s.rect(x, y, cw_, 250, fill="white", stroke=col if i == 4 else LINE, sw=3 if i == 4 else 2, rx=18, extra='filter="url(#sh)"')
        s.rect(x, y, cw_, 56, fill=col, rx=18)
        s.rect(x, y + 30, cw_, 26, fill=col)
        s.text(x + 22, y + 38, t, 26, "white", "700")
        s.text(x + 22, y + 96, sub, 26 if i != 4 else 34, NAVY if i != 4 else GREEN, "700")
        for j, ln in enumerate(lines):
            s.text(x + 22, y + 140 + j * 36, ln, 21, SLATE, extra='' if i != 4 or j < 2 else '')
        if i < 4:
            arrow_h(s, x + cw_ + 8, x + cw_ + gap - 8, y + 125)
    # ---------------- B) Çalışma
    y += 300
    s.rect(0, y - 30, W, 8, fill=LINE)
    s.text(60, y + 40, "B", 40, BLUE, "800"); s.text(110, y + 40, "Çalışma · her görüntüde", 36, NAVY, "700")
    y += 100

    def step_head(y0, n, title, color=BLUE):
        s.add('<circle cx="100" cy="%.1f" r="34" fill="%s"/>' % (y0 + 30, color))
        s.text(100, y0 + 41, str(n), 34, "white", "700", "middle")
        s.text(156, y0 + 42, title, 34, NAVY, "700")

    PX, PW = 600, 680          # görsel sütunu
    PH = PW * FH / FW

    def ov(x0, y0, wpx):
        k = wpx / FW
        return lambda bx, by: (x0 + bx * k, y0 + by * k), k

    # ---- 1) Görüntü
    step_head(y, 1, "Görüntü girişi")
    s.para(60, y + 110, "Fotoğraf, klasör ya da video. Video karelere ayrılır ve kare kare işlenir. Her kare aynı yoldan geçer.", 36)
    s.photo(PX, y, PW)
    s.rect(PX + 14, y + 14, 252, 40, fill="#0f172a", rx=8, op=0.78)
    s.text(PX + 30, y + 42, "%d × %d piksel" % (FW, FH), 22, "white", "600")
    s.rect(PX + PW + 50, y, 390, 190, fill="#f8fafc", stroke=LINE, sw=2, rx=14)
    s.text(PX + PW + 74, y + 48, "Komut", 22, MUTED, "600")
    s.text(PX + PW + 74, y + 92, "python run.py", 24, NAVY, "600", family=MONO)
    s.text(PX + PW + 74, y + 128, "  <görüntü | klasör | video>", 21, SLATE, family=MONO)
    s.text(PX + PW + 74, y + 165, "Model: weights/yolo26n_final.pt", 19, MUTED)
    y += PH + 90

    # ---- 2) Sis ölçümü
    s.line(60, y - 45, W - 60, y - 45, LINE, 2)
    step_head(y, 2, "Sis ölçümü")
    yy = s.para(60, y + 110, "Kare 160×120'ye küçültülür (~1 ms). Her pikselin mavi, yeşil ve kırmızı değerlerinin en küçüğü alınır; 5×5 yerel minimum uygulanır; haritanın en koyu %5'lik dilimi okunur: dark.", 36)
    yy = s.para(60, yy + 22, "Sis her yere aynı parlaklığı eklediği için harita sisli karede yükselir.", 36)
    yy = s.para(60, yy + 22, "Videoda sınıfın değişmesi için 5 ardışık kare gerekir.", 36, fill=MUTED)
    ty, tw = y, 300
    th = tw * 0.75
    s.photo(PX, ty, tw)
    s.text(PX + tw / 2, ty + th + 30, "görüntü", 20, MUTED, anchor="middle")
    arrow_h(s, PX + tw + 14, PX + tw + 74, ty + th / 2)
    s.defs.append('<clipPath id="cs"><rect x="%d" y="%.1f" width="%d" height="%.1f" rx="10"/></clipPath>' % (PX + tw + 90, ty, tw, th))
    small = cv2.resize(cv2.resize(frame, ANALYSIS_SIZE, interpolation=cv2.INTER_AREA), (480, 360), interpolation=cv2.INTER_NEAREST)
    s.defs.append('<image id="small" width="480" height="360" href="%s"/>' % b64(small, ".png"))
    s.add('<g clip-path="url(#cs)"><use href="#small" transform="translate(%d,%.1f) scale(%.5f)"/></g>' % (PX + tw + 90, ty, tw / 480))
    s.rect(PX + tw + 90, ty, tw, th, stroke=LINE, sw=2, rx=10)
    s.text(PX + tw + 90 + tw / 2, ty + th + 30, "160×120'ye küçült", 20, MUTED, anchor="middle")
    arrow_h(s, PX + 2 * tw + 104, PX + 2 * tw + 164, ty + th / 2)
    dx = PX + 2 * tw + 180
    s.add('<use href="#dmap" transform="translate(%d,%.1f) scale(%.5f)"/>' % (dx, ty, tw / 480))
    s.rect(dx, ty, tw, th, stroke=LINE, sw=2, rx=10)
    s.text(dx + tw / 2, ty + th + 30, "karanlık kanal haritası", 20, MUTED, anchor="middle")
    # gösterge
    gy = ty + th + 110
    gx, gw, vmax = PX, 1120, 0.8
    X = lambda v: gx + gw * v / vmax
    s.text(gx, gy - 38, "dark = %.2f" % feats["dark"], 32, NAVY, "700")
    segs = [(0, THRESHOLDS["t_haze"], "#86efac", "Net"), (THRESHOLDS["t_haze"], FOG_LEVEL_EDGES[0], "#fde68a", "Hafif sis"),
            (FOG_LEVEL_EDGES[0], FOG_LEVEL_EDGES[1], "#fdba74", "Orta sis"), (FOG_LEVEL_EDGES[1], vmax, "#fca5a5", "Yoğun sis")]
    for v0, v1, col, lab in segs:
        s.rect(X(v0), gy, X(v1) - X(v0), 46, fill=col)
        s.text((X(v0) + X(v1)) / 2, gy + 31, lab, 22, "#1f2937", "600", "middle")
    for v in (0, THRESHOLDS["t_haze"], FOG_LEVEL_EDGES[0], FOG_LEVEL_EDGES[1], vmax):
        s.line(X(v), gy + 46, X(v), gy + 62, MUTED, 2)
        s.text(X(v), gy + 88, ("%.2f" % v).replace(".", ","), 20, MUTED, anchor="middle")
    mx = X(min(feats["dark"], vmax))
    s.add('<path d="M%.1f,%.1f l-14,-24 l28,0 z" fill="%s"/>' % (mx, gy - 4, NAVY))
    s.line(mx, gy - 4, mx, gy + 46, NAVY, 3)
    ry = gy + 130
    chip = {"hafif": "#f59e0b", "orta": ORANGE, "yoğun": RED, "temiz": GREEN}[cond_key]
    s.rect(gx, ry, 420, 64, fill=chip, rx=14)
    s.text(gx + 210, ry + 43, "Sonuç: " + cond_text, 29, "white", "700", "middle")
    s.text(gx + 450, ry + 28, "Sis eşiği 0,21 (üstü sisli). Düzey eşikleri 0,40 ve 0,53;", 21, SLATE)
    s.text(gx + 450, ry + 56, "düzey yalnızca etiket içindir, tespiti değiştirmez.", 21, SLATE)
    s.text(gx, ry + 112, "Doğruluk · test kümesi: sisli/net 40/40, sis düzeyi 25/30 (hatalar komşu düzeye kayıyor)", 21, MUTED)
    s.text(gx, ry + 142, "Doğruluk · doğrulama karoları: sisli/net 379/396, sis düzeyi 131/152", 21, MUTED)
    y = ry + 200

    # ---- 3) İsteğe bağlı sis giderme
    s.line(60, y - 30, W - 60, y - 30, LINE, 2)
    step_head(y, 3, "Sis giderme · isteğe bağlı", ORANGE)
    s.para(60, y + 110, "Varsayılan olarak kapalıdır: model ham görüntüyle çalışır. Açılırsa (--enhance adaptive) sisli karede her parçaya ayrı Fast DCP uygulanır. Önceki deneyde hiçbir giderme yöntemi ham modeli geçemedi.", 36)
    pw3 = 500
    s.rect(PX, y + 10, 150, 56, fill=GREEN, rx=28)
    s.add('<circle cx="%d" cy="%d" r="22" fill="white"/>' % (PX + 28, y + 38))
    s.text(PX + 84, y + 47, "KAPALI", 18, "white", "700", "middle")
    s.text(PX + 175, y + 47, "varsayılan", 22, GREEN, "600")
    h3 = s.photo(PX, y + 100, pw3)
    s.rect(PX, y + 100, pw3, h3, stroke=GREEN, sw=5, rx=10)
    s.text(PX + pw3 / 2, y + 100 + h3 + 34, "ham görüntü → modele", 24, GREEN, "700", "middle")
    s.text(PX + pw3 + 55, y + 100 + h3 / 2 + 8, "ya da", 22, MUTED, "600", "middle")
    x3 = PX + pw3 + 110
    h3b = s.photo(x3, y + 100, pw3, ref="enh")
    s.rect(x3, y + 100, pw3, h3b, stroke=ORANGE, sw=4, rx=10, dash="14 9")
    s.text(x3 + pw3 / 2, y + 100 + h3b + 34, "Fast DCP uygulanmış (açık olsaydı)", 24, ORANGE, "700", "middle")
    y += 100 + h3 + 110

    # ---- 4) Parçalara bölme
    s.line(60, y - 40, W - 60, y - 40, LINE, 2)
    step_head(y, 4, "Parçalara bölme")
    yy = s.para(60, y + 110, "Büyük görüntüde küçük insanlar kaybolmasın diye görüntü 640×640 parçalara ayrılır. Parçalar 512 piksel adımla kaydırılır: %20 üst üste biner, iki parçanın sınırındaki kişi kaçmaz.", 36)
    yy = s.para(60, yy + 22, "Parçalar 16'lık gruplarla modele verilir.", 36, fill=MUTED)
    s.photo(PX, y, PW)
    P, k = ov(PX, y, PW)
    cols = ["#2563eb", "#16a34a", "#ea580c", "#9333ea"]
    for i, (tx, ty_) in enumerate(tiles):
        px_, py_ = P(tx, ty_)
        s.rect(px_, py_, TILE * k, TILE * k, fill=cols[(i + (i // len(xs))) % 4], stroke="white", sw=2, op=0.20)
        s.rect(px_, py_, TILE * k, TILE * k, stroke=cols[(i + (i // len(xs))) % 4], sw=2.5)
    s.rect(PX + PW + 50, y, 390, 150, fill="#f8fafc", stroke=LINE, sw=2, rx=14)
    s.text(PX + PW + 74, y + 56, "%d × %d = %d parça" % (len(xs), len(ys), len(tiles)), 32, NAVY, "700")
    s.text(PX + PW + 74, y + 96, "her biri 640×640 piksel", 22, SLATE)
    s.text(PX + PW + 74, y + 128, "adım 512 · %20 bindirme", 22, SLATE)
    # bir parçanın büyütülmüşü (ilk insan içeren parça)
    zi = next((i for i, (tx, ty_) in enumerate(tiles) if any(tx <= (b[0] + b[2]) / 2 < tx + TILE and ty_ <= (b[1] + b[3]) / 2 < ty_ + TILE for b in boxes)), 0)
    tx, ty_ = tiles[zi]
    zx, zy, zs = PX + PW + 50, y + 190, 390
    zcid = s.uid("z")
    s.defs.append('<clipPath id="%s"><rect x="%d" y="%d" width="%d" height="%d" rx="10"/></clipPath>' % (zcid, zx, zy, zs, zs))
    s.add('<g clip-path="url(#%s)"><use href="#photo" transform="translate(%.1f,%.1f) scale(%.5f)"/></g>' % (zcid, zx - tx * zs / TILE, zy - ty_ * zs / TILE, zs / TILE))
    s.rect(zx, zy, zs, zs, stroke=cols[(zi + (zi // len(xs))) % 4], sw=5, rx=10)
    px_, py_ = P(tx, ty_)
    s.line(px_ + TILE * k, py_, zx, zy, cols[(zi + (zi // len(xs))) % 4], 2, dash="6 6")
    s.line(px_ + TILE * k, py_ + TILE * k, zx, zy + zs, cols[(zi + (zi // len(xs))) % 4], 2, dash="6 6")
    s.text(zx + zs / 2, zy + zs + 32, "modele giren bir parça", 20, MUTED, anchor="middle")
    y += max(PH, 190 + zs + 50) + 90

    # ---- 5) Tespit
    s.line(60, y - 45, W - 60, y - 45, LINE, 2)
    step_head(y, 5, "İnsan tespiti · %s" % a.model, GREEN)
    s.para(60, y + 110, "Model her parçayı ayrı ayrı tarar ve insan olabilecek yerlere kutu ve güven skoru verir. Güven skoru 0,25'in altındaki kutular atılır. Kutular parçadan görüntü koordinatına taşınır.", 36)
    s.photo(PX, y, PW)
    P, k = ov(PX, y, PW)
    for b, sc in zip(raw_boxes, raw_scores):
        x1, y1 = P(b[0], b[1]); x2, y2 = P(b[2], b[3])
        s.rect(x1, y1, x2 - x1, y2 - y1, stroke="#22d3ee", sw=3)
        lab = ("%.2f" % sc).replace(".", ",")
        s.rect(x1, y1 - 24, 52, 22, fill="#0891b2", rx=4)
        s.text(x1 + 26, y1 - 7, lab, 16, "white", "700", "middle")
    s.rect(PX + PW + 50, y, 390, 140, fill="#f8fafc", stroke=LINE, sw=2, rx=14)
    s.text(PX + PW + 74, y + 58, "%d ham kutu" % n_raw, 32, NAVY, "700")
    s.text(PX + PW + 74, y + 98, "aynı kişi birden çok parçada", 21, SLATE)
    s.text(PX + PW + 74, y + 126, "bulunmuş olabilir", 21, SLATE)
    y += PH + 90

    # ---- 6) Birleştirme (NMS)
    s.line(60, y - 45, W - 60, y - 45, LINE, 2)
    step_head(y, 6, "Birleştirme")
    s.para(60, y + 110, "Çakışan kutulardan en güvenilir olanı tutulur, diğerleri elenir (NMS, örtüşme eşiği 0,3). Böylece aynı kişi iki kez sayılmaz.", 36)
    s.photo(PX, y, PW)
    P, k = ov(PX, y, PW)
    for b in boxes:
        x1, y1 = P(b[0], b[1]); x2, y2 = P(b[2], b[3])
        s.rect(x1, y1, x2 - x1, y2 - y1, stroke=YELLOW, sw=4)
    s.rect(PX + PW + 50, y, 390, 140, fill="#f8fafc", stroke=LINE, sw=2, rx=14)
    s.text(PX + PW + 74, y + 58, "%d  →  %d kutu" % (n_raw, n_fin), 36, NAVY, "700")
    s.text(PX + PW + 74, y + 98, "ham kutular birleştirildi:", 21, SLATE)
    s.text(PX + PW + 74, y + 126, "%d insan" % n_fin, 21, SLATE, "700")
    # NMS mini şeması
    mx0, my0 = PX + PW + 50, y + 180
    s.rect(mx0, my0, 390, 235, fill="white", stroke=LINE, sw=2, rx=14)
    s.rect(mx0 + 40, my0 + 50, 90, 90, stroke="#22d3ee", sw=3)
    s.rect(mx0 + 66, my0 + 66, 90, 90, stroke="#22d3ee", sw=3)
    s.text(mx0 + 98, my0 + 38, "0,81", 17, "#0891b2", "700", "middle"); s.text(mx0 + 136, my0 + 178, "0,64", 17, "#0891b2", "700", "middle")
    arrow_h(s, mx0 + 175, mx0 + 235, my0 + 100)
    s.rect(mx0 + 280, my0 + 50, 90, 90, stroke=YELLOW, sw=5)
    s.text(mx0 + 325, my0 + 38, "0,81", 17, "#a16207", "700", "middle")
    s.text(mx0 + 195, my0 + 222, "örnek: en güvenilir tutulur", 18, MUTED, anchor="middle")
    y += PH + 90

    # ---- 7) Çıktı
    s.line(60, y - 45, W - 60, y - 45, LINE, 2)
    step_head(y, 7, "Çıktı", ORANGE)
    s.para(60, y + 110, "Kutular ve bilgi etiketi görüntüye çizilir. Her çalıştırma kendi klasörüne yazar: out/<tarih_saat>/", 36)
    s.photo(PX, y, PW)
    P, k = ov(PX, y, PW)
    for b in boxes:
        x1, y1 = P(b[0], b[1]); x2, y2 = P(b[2], b[3])
        s.rect(x1, y1, x2 - x1, y2 - y1, stroke=YELLOW, sw=4)
    # HUD (vektör)
    hx, hy, hh = PX + 14, y + 14, 52
    dotc = {"hafif": "#fde047", "orta": "#fb923c", "yoğun": "#ef4444", "temiz": "#4ade80"}[cond_key]
    segs = [(cond_text, "white", 258), ("İnsan: %d" % n_fin, "#fde047", 148), ("İyileştirme: yok", "#cbd5e1", 214)]
    s.rect(hx, hy, 38 + sum(w for *_, w in segs) + 30, hh, fill="#111827", rx=8, op=0.88)
    s.add('<circle cx="%d" cy="%d" r="8" fill="%s"/>' % (hx + 22, hy + hh / 2, dotc))
    cx_ = hx + 40
    for i, (t, c, w_) in enumerate(segs):
        s.text(cx_, hy + 34, t, 21, c, "700")
        cx_ += w_ + 10
        if i < 2:
            s.line(cx_ - 6, hy + 12, cx_ - 6, hy + hh - 12, "#4b5563", 2)
            cx_ += 12
    # açıklama okları
    cx0 = PX + PW + 60
    items = [("görüntü türü ve sis düzeyi", hx + 110, hy + hh + 2, y + 60),
             ("bulunan insan sayısı", hx + 330, hy + hh + 2, y + 120),
             ("sis giderme açık mı?", hx + 480, hy + hh + 2, y + 180)]
    for t, ax_, ay_, ty2 in items:
        s.add('<circle cx="%d" cy="%d" r="7" fill="%s"/>' % (cx0 - 14, ty2 - 8, YELLOW))
        s.text(cx0, ty2, t, 23, SLATE, "600")
    s.rect(PX + PW + 50, y + 240, 390, 190, fill="#f8fafc", stroke=LINE, sw=2, rx=14)
    s.text(PX + PW + 74, y + 284, "Dosyalar", 22, MUTED, "600")
    for j, f in enumerate(("<kare>.jpg", "detections.csv", "ozet.txt")):
        s.text(PX + PW + 74, y + 326 + j * 36, f, 23, NAVY, "600", family=MONO)
    s.rect(PX + PW + 50, y + 4 + 480, 24, 24, stroke=YELLOW, sw=4)
    s.text(PX + PW + 90, y + 4 + 500, "model bir insan buldu", 22, SLATE)
    y += PH + 80

    # ---- alt bilgi
    s.rect(60, y, W - 120, 90, fill="#f1f5f9", rx=14)
    s.text(W / 2, y + 38, "Bu örnek için toplam süre: %.0f ms (RTX 5060 Laptop, ham görüntü, %d parça)" % (info["total_ms"], len(tiles)), 24, NAVY, "600", "middle")
    s.text(W / 2, y + 70, "Şemadaki tüm değerler (dark, parça sayısı, kutular, süre) bu görüntüden docs/img/make_schema.py ile hesaplandı.", 20, MUTED, anchor="middle")
    H = y + 150

    svg = ('<svg xmlns="http://www.w3.org/2000/svg" width="%d" height="%d" viewBox="0 0 %d %d" role="img" '
           'aria-label="Sistem çalışma şeması">\n<defs>%s</defs>\n<rect width="100%%" height="100%%" fill="white"/>\n%s\n</svg>\n') % (
        W, H, W, H, "\n".join(s.defs), "\n".join(s.d))
    with open(a.out, "w", encoding="utf-8") as f:
        f.write(svg)
    print("Yazıldı:", a.out, "| %d KB | %dx%d" % (len(svg) // 1024, W, H))


if __name__ == "__main__":
    main()
