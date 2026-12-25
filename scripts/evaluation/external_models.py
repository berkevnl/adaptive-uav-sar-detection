"""Nihai modeli ve hazır modelleri test kümesinde, üç ölçekte, projenin ortak değerlendiricisiyle ölçer.

Karo, NMS, eşleşme ve AP kodu compare_models.py dosyasından alınır.
Kutular küçültülen karede bulunur, özgün koordinata taşınır ve özgün etiketle eşleştirilir.
Çıktı: results/external/kareler/<model>.json (ölçek başına, kare başına skor ve eşleşme).

Kullanım (proje kökünden):
  python scripts/evaluation/external_models.py --data <test-seti> --weights <hazır ağırlık klasörü> [--models cvit ...]
"""
import argparse
import json
import os
import sys

import cv2

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SCALES = (1.0, 0.75, 0.5)
# ad -> (ağırlık dosyası, giriş boyutu). Bizim ağırlık repodan, diğerleri --weights klasöründen okunur.
# Karo her zaman 640 pikseldir; 1280'de karo büyütülerek verilir.
MODELS = {
    "bizim_yolo26n": (os.path.join(ROOT, "results", "training", "yolo26n", "weights", "yolo26n_final.pt"), 640),
    "aerialperson_l": ("aerialperson_yolo26l.pt", 640),
    "aerialperson_n": ("aerialperson_yolo26n.pt", 640),
    "yehort_n_1280": ("yehort_yolo11n.pt", 1280),
    "yehort_n_640": ("yehort_yolo11n.pt", 640),
    "cvit": ("cvit.pt", 640),
}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "external", "kareler"))
    ap.add_argument("--models", nargs="+", choices=list(MODELS), default=list(MODELS))
    a = ap.parse_args()
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import compare_models as cm
    from ultralytics import YOLO

    items = cm.load_set("test", a.data)
    os.makedirs(a.out, exist_ok=True)
    for name in a.models:
        weights, imgsz = MODELS[name]
        model = YOLO(os.path.join(a.weights, weights))

        def detect(tiles):
            return [(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy())
                    for r in model.predict(tiles, imgsz=imgsz, conf=cm.CONF_MIN, verbose=False)]

        out = {"%.2f" % s: [] for s in SCALES}
        for groups, img_path, lab_path in items:
            img = cm.read_image(img_path)
            h, w = img.shape[:2]
            gt = cm.read_labels(lab_path, w, h)
            for s in SCALES:
                frame = img if s == 1 else cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
                boxes, scores = cm.nms_keep(*cm.detect_frame(detect, frame), cm.NMS_IOU)
                tp = cm.match_frame(boxes / s, scores, gt)
                out["%.2f" % s].append(dict(grup=groups[1], n_gt=len(gt), skor=[round(float(x), 6) for x in scores],
                                            dogru=[int(x) for x in tp]))
        with open(os.path.join(a.out, name + ".json"), "w", encoding="utf-8") as f:
            json.dump(out, f, separators=(",", ":"))
        print(name, {k: round(cm.metrics([dict(scores=x["skor"], tp=x["dogru"], n_gt=x["n_gt"]) for x in v])["mAP50"], 3)
                     for k, v in out.items()}, flush=True)


if __name__ == "__main__":
    main()
