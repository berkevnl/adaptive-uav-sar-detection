"""Mimari deneyi için eğitim: temel YOLO26n ile aynı ayarlar, yalnızca model yapılandırması farklı.

Ayarlar results/training/yolo26n/egitim/args.yaml ile aynıdır (100 epoch, patience 20, batch 16, imgsz 640, tohum 42).
Önceden eğitilmiş yolo26n.pt ağırlıklarının uyan katmanları aktarılır, yeni katmanlar sıfırdan öğrenilir.

Kullanım:
  python scripts/training/train_arch.py --cfg scripts/training/configs/yolo26-p2.yaml --name p2 \
      --data <egitim.yaml> --project <çıktı klasörü> [--seed 42] [--device 0]
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ultralytics import YOLO  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cfg", default=None)
    ap.add_argument("--name", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--project", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="0")
    ap.add_argument("--pretrained", default="yolo26n.pt")
    ap.add_argument("--resume", help="yarım kalan eğitimin last.pt dosyası: kaldığı epoch'tan devam eder")
    ap.add_argument("--nwd", action="store_true", help="kutu kaybına NWD terimi ekle (nwd.py)")
    a = ap.parse_args()
    if a.nwd:
        import nwd
        nwd.apply()
    if a.resume:
        YOLO(a.resume).train(resume=True)
        return
    model = YOLO(a.cfg)
    model.train(data=a.data, project=a.project, name=a.name, exist_ok=True, pretrained=a.pretrained,
                epochs=100, patience=20, batch=16, imgsz=640, workers=4, optimizer="auto", seed=a.seed,
                deterministic=True, cos_lr=False, close_mosaic=10, amp=True, lr0=0.01, flipud=0.0, fliplr=0.5,
                mosaic=1.0, device=a.device, plots=True)


if __name__ == "__main__":
    main()
