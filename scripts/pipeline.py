"""Uçtan uca hat: kare -> bozulma analizi -> iyileştirme seçimi -> iyileştirme -> insan tespiti.

Kullanım (proje kökünden):
  python scripts/pipeline.py --weights <best.pt> --source <görüntü | klasör | video> [seçenekler]

Seçenekler:
  --mode tiled|single     tiled: 640 px karolarla dilimleme (tam kare, nihai yöntem).
                          single: tek 640 giriş (gecikme ölçümü için; kare 640x640 olmalı).
  --enhance none|adaptive|dcp|clahe   Varsayılan: none (ham E0, ana sistem).
                          adaptive: kural tabanlı seçim (opsiyonel; sentetik ablasyonda ham modelin altında kaldı).
                          dcp = hep Fast DCP, clahe = hep LAB-CLAHE (ablasyon).
  --hysteresis N          Yöntem değişimi için gereken ardışık kare. Varsayılan: video için 5,
                          görüntü klasörü için 1 (klasördeki görüntüler birbirinin devamı sayılmaz).
  --save-dir DIR          Kutuları çizilmiş kareleri kaydeder.     --csv FILE  Tespitleri CSV'ye yazar.

Ağırlık olarak .pt ya da TensorRT .engine dosyası verilebilir (Ultralytics ikisini de açar).

Hat nasıl çalışır (tiled):
  1. Analiz ve karar TÜM KARE için bir kez yapılır (160x120'ye küçültülmüş kare, ~1 ms).
  2. Seçilen iyileştirme her 640x640 karoya AYRI uygulanır. Model karolarla ve karo başına
     bozulma/iyileştirmeyle eğitildiği için eğitim dağılımına uyar; ayrıca DCP süresi karo
     boyutuyla sınırlı kalır.
  3. Tüm karolar YOLO'ya verilir, kutular kare koordinatlarına taşınır, NMS uygulanır.
"""
import argparse
import csv
import glob
import os
import time

import cv2
import numpy as np
import torch
from torchvision.ops import nms as torch_nms
from ultralytics import YOLO

from imgproc.select_enhancement import (DARK, HAZE, NET, EnhancementSelector,
                                        apply_method)

TILE = 640     # modelin eğitildiği karo boyutu
STRIDE = 512   # karo adımı (%20 bindirme). tiling.py ile aynı nihai ayar
CONF = 0.25    # tespit güven eşiği (nihai ayar)
NMS_IOU = 0.3  # karolar arası NMS eşiği (nihai ayar)

# Ablasyon modlarında sınıf sabitlenir ve analiz yapılmaz.
FORCED_CLASS = {"none": NET, "dcp": HAZE, "clahe": DARK}
IMAGE_EXT = (".jpg", ".jpeg", ".png", ".bmp")


def tile_starts(total, stride=STRIDE):
    """Bir eksendeki karo başlangıçları. Son karo kenara yaslanır, böylece kare tamamen kaplanır."""
    last = max(total - TILE, 0)
    starts = list(range(0, last + 1, stride))
    if starts[-1] != last:
        starts.append(last)
    return starts


class Pipeline:
    def __init__(self, weights, mode="tiled", enhance="none", hysteresis=5,
                 conf=CONF, nms_iou=NMS_IOU, device=None, half=False):
        self.model = YOLO(weights)
        self.mode, self.enhance = mode, enhance
        self.conf, self.nms_iou = conf, nms_iou
        # Ortak predict ayarları. half yalnızca istenirse eklenir (Ultralytics bu parametre için uyarı verir).
        self.predict_args = dict(imgsz=TILE, conf=conf, device=device, verbose=False)
        if half:
            self.predict_args["half"] = True
        # Seçici yalnızca adaptif modda kullanılır; histerezis durumunu kareler arasında taşır.
        self.selector = EnhancementSelector(hysteresis=hysteresis) if enhance == "adaptive" else None

    # ------------------------------------------------------------------ adımlar
    def _decide(self, frame):
        """Bu kare hangi sınıf? (adaptif: analiz + kural + histerezis, ablasyon: sabit)"""
        if self.selector is not None:
            return self.selector.decide(frame)
        return {"raw_class": None, "class": FORCED_CLASS[self.enhance]}

    def _enhance(self, img, cls):
        """Seçilen yöntemi uygular. Ablasyon modlarında kenar denetimi kapalıdır (saf 'hep uygula')."""
        ratio = self.selector.edge_min_ratio if self.selector is not None else 0.0
        return apply_method(img, cls, ratio)

    def _detect_single(self, img):
        r = self.model.predict(img, **self.predict_args)[0]
        return r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()

    def _detect_tiled(self, frame, cls):
        """Karoları kes, her birini iyileştir, hepsini YOLO'ya ver, kutuları kare koordinatına taşı."""
        H, W = frame.shape[:2]
        tiles, offsets, methods, t_enh = [], [], [], 0.0
        for y in tile_starts(H):
            for x in tile_starts(W):
                t0 = time.perf_counter()
                tile, method, _ = self._enhance(frame[y:y + TILE, x:x + TILE], cls)
                t_enh += time.perf_counter() - t0
                tiles.append(tile)
                offsets.append((x, y))
                methods.append(method)
        t0 = time.perf_counter()
        boxes, scores = [], []
        for i in range(0, len(tiles), 16):   # 16'lı gruplar halinde (bellek için)
            results = self.model.predict(tiles[i:i + 16], **self.predict_args)
            for (x, y), r in zip(offsets[i:i + 16], results):
                b = r.boxes.xyxy.cpu().numpy()
                if len(b):
                    boxes.append(b + np.array([x, y, x, y], np.float32))
                    scores.append(r.boxes.conf.cpu().numpy())
        t_det = time.perf_counter() - t0
        boxes = np.concatenate(boxes) if boxes else np.zeros((0, 4), np.float32)
        scores = np.concatenate(scores) if scores else np.zeros(0, np.float32)
        return boxes, scores, methods, t_enh * 1000, t_det * 1000

    def _nms(self, boxes, scores):
        if len(boxes) == 0:
            return boxes, scores
        keep = torch_nms(torch.tensor(boxes), torch.tensor(scores), self.nms_iou).numpy()
        return boxes[keep], scores[keep]

    # ------------------------------------------------------------------ ana giriş
    def process(self, frame):
        """Bir kareyi işler. (kutular [N,4 xyxy], skorlar [N], bilgi sözlüğü) döndürür.

        bilgi: sınıf kararı, uygulanan yöntem(ler) ve aşama başına süre (ms).
        """
        t_start = time.perf_counter()
        info = self._decide(frame)
        t_analysis = (time.perf_counter() - t_start) * 1000

        if self.mode == "single":
            t0 = time.perf_counter()
            img, method, reverted = self._enhance(frame, info["class"])
            t_enh = (time.perf_counter() - t0) * 1000
            t0 = time.perf_counter()
            boxes, scores = self._detect_single(img)
            t_det = (time.perf_counter() - t0) * 1000
            methods = [method]
        else:
            boxes, scores, methods, t_enh, t_det = self._detect_tiled(frame, info["class"])

        t0 = time.perf_counter()
        boxes, scores = self._nms(boxes, scores)
        t_nms = (time.perf_counter() - t0) * 1000

        names, counts = np.unique(methods, return_counts=True)
        info.update(methods={str(n): int(c) for n, c in zip(names, counts)},  # yöntem -> karo sayısı
                    analysis_ms=t_analysis, enhance_ms=t_enh, detect_ms=t_det, nms_ms=t_nms,
                    total_ms=(time.perf_counter() - t_start) * 1000)
        return boxes, scores, info


# ---------------------------------------------------------------------- giriş / çıkış
def read_frames(source):
    """Görüntü, görüntü klasörü ya da video dosyasından (ad, kare) üretir. İkinci değer: video mu?"""
    if os.path.isdir(source):
        files = sorted(f for f in glob.glob(os.path.join(source, "*")) if f.lower().endswith(IMAGE_EXT))
        return ((os.path.basename(f), cv2.imdecode(np.fromfile(f, np.uint8), cv2.IMREAD_COLOR))
                for f in files), False
    if source.lower().endswith(IMAGE_EXT):
        return iter([(os.path.basename(source), cv2.imdecode(np.fromfile(source, np.uint8), cv2.IMREAD_COLOR))]), False

    def video():
        cap = cv2.VideoCapture(source)
        n = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            yield "frame_%06d" % n, frame
            n += 1
        cap.release()
    return video(), True


def draw(frame, boxes, scores, info):
    out = frame.copy()
    for (x1, y1, x2, y2), s in zip(boxes, scores):
        cv2.rectangle(out, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 255), 2)
    label = "%s | %s | %d tespit" % (info["class"], ",".join(info["methods"]) or "-", len(boxes))
    cv2.putText(out, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)
    return out


def summarize(timings, warmup=5):
    """Aşama başına medyan ve p95 süre. İlk kareler (model ısınması) hariç tutulur."""
    rows = timings[warmup:] if len(timings) > warmup + 1 else timings
    print("\nSüre özeti (%d kare, ilk %d kare ısınma olarak atlandı):" % (len(rows), len(timings) - len(rows)))
    for key in ("analysis_ms", "enhance_ms", "detect_ms", "nms_ms", "total_ms"):
        v = [r[key] for r in rows]
        print("  %-12s medyan %7.1f ms   p95 %7.1f ms" % (key, np.median(v), np.percentile(v, 95)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--source", required=True, help="görüntü, görüntü klasörü ya da video")
    ap.add_argument("--mode", choices=("tiled", "single"), default="tiled")
    ap.add_argument("--enhance", choices=("adaptive", "none", "dcp", "clahe"), default="none")
    ap.add_argument("--hysteresis", type=int, default=None)
    ap.add_argument("--conf", type=float, default=CONF)
    ap.add_argument("--device", default=None)
    ap.add_argument("--half", action="store_true", help="FP16 çıkarım")
    ap.add_argument("--save-dir", default=None)
    ap.add_argument("--csv", default=None)
    args = ap.parse_args()

    frames, is_video = read_frames(args.source)
    hysteresis = args.hysteresis if args.hysteresis is not None else (5 if is_video else 1)
    pipe = Pipeline(args.weights, args.mode, args.enhance, hysteresis, args.conf,
                    device=args.device, half=args.half)
    if args.save_dir:
        os.makedirs(args.save_dir, exist_ok=True)

    timings, det_rows = [], []
    for name, frame in frames:
        boxes, scores, info = pipe.process(frame)
        timings.append(info)
        print("%-28s sınıf=%-8s yöntem=%-22s tespit=%3d  %6.1f ms" % (
            name, info["class"], dict(info["methods"]), len(boxes), info["total_ms"]))
        det_rows += [(name, *map(float, b), float(s)) for b, s in zip(boxes, scores)]
        if args.save_dir:
            cv2.imencode(".jpg", draw(frame, boxes, scores, info))[1].tofile(
                os.path.join(args.save_dir, os.path.splitext(name)[0] + ".jpg"))

    if timings:
        summarize(timings)
    if args.csv:
        with open(args.csv, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["kare", "x1", "y1", "x2", "y2", "skor"])
            w.writerows(det_rows)
        print("Tespitler yazıldı:", args.csv)


if __name__ == "__main__":
    main()
