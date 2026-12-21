"""Tek komutla çalıştırma: görüntü, klasör ya da video üzerinde kazazede tespiti.

Kullanım (proje kökünden):
  python run.py <kaynak>
  python run.py <kaynak> --weights <best.pt> --out <klasör> --enhance none

Çıktılar, her çalıştırma için yeni bir klasöre yazılır (out/<zaman>/):
  <kare>.jpg      Kutuları çizilmiş kareler
  detections.csv  Her tespit: kare, kutu (x1, y1, x2, y2), güven skoru
  ozet.txt        Kare başına sınıf, uygulanan yöntem, tespit sayısı ve süre; toplam özet

Varsayılan ağırlık: results/training/yolo26n/weights/yolo26n_final.pt (ayrıntı: results/training/yolo26n/README.md).
"""
import argparse
import csv
import datetime
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.join(ROOT, "scripts")
DEFAULT_WEIGHTS = os.path.join(ROOT, "results", "training", "yolo26n", "weights", "yolo26n_final.pt")
DEFAULT_OUT = os.path.join(ROOT, "out")
REQUIRED_PACKAGES = ("ultralytics", "torch", "torchvision", "cv2", "numpy")


def preflight(source, weights):
    """Çalıştırmadan önce eksikleri listeler. Boş liste: her şey hazır."""
    problems = []
    if sys.version_info < (3, 9):
        problems.append("Python 3.9 veya üstü gerekli (şu an %d.%d)." % sys.version_info[:2])
    missing = []
    for name in REQUIRED_PACKAGES:
        try:
            __import__(name)
        except ImportError:
            missing.append(name)
    if missing:
        problems.append("Eksik paket(ler): %s. Çözüm: pip install -r requirements.txt"
                        % ", ".join(missing))
    if not os.path.exists(source):
        problems.append("Kaynak bulunamadı: %s" % source)
    if not os.path.isfile(weights):
        problems.append("Ağırlık dosyası bulunamadı: %s\n  Nihai ağırlığı bu konuma koyun ya da --weights ile belirtin "
                        "(ayrıntı: results/training/yolo26n/README.md)." % weights)
    return problems


def main():
    ap = argparse.ArgumentParser(description="Kazazede tespiti: tek komutla çalıştırma.")
    ap.add_argument("source", help="görüntü, görüntü klasörü ya da video dosyası")
    ap.add_argument("--weights", default=DEFAULT_WEIGHTS, help="YOLO ağırlığı (.pt)")
    ap.add_argument("--out", default=DEFAULT_OUT, help="çıktıların yazılacağı klasör")
    ap.add_argument("--enhance", choices=("none", "adaptive", "dcp"), default="none",
                    help="iyileştirme. Varsayılan none (ana sistem). adaptive opsiyoneldir.")
    ap.add_argument("--conf", type=float, default=None, help="güven eşiği: 0,25 kurtarma modu (varsayılan), 0,40 dengeli mod")
    ap.add_argument("--device", default=None, help="örn. 0 (GPU) ya da cpu")
    args = ap.parse_args()

    problems = preflight(args.source, args.weights)
    if problems:
        print("Çalıştırılamadı:")
        for p in problems:
            print("  - " + p)
        sys.exit(1)

    sys.path.insert(0, SCRIPTS)
    from pipeline import CONF, Pipeline, draw, read_frames, summarize  # noqa: E402
    import cv2  # noqa: E402

    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = os.path.join(args.out, stamp)
    os.makedirs(out_dir, exist_ok=True)

    frames, is_video = read_frames(args.source)
    hysteresis = 5 if is_video else 1
    conf = args.conf if args.conf is not None else CONF
    pipe = Pipeline(args.weights, "tiled", args.enhance, hysteresis, conf, device=args.device)

    timings, det_rows, lines = [], [], []
    for name, frame in frames:
        boxes, scores, info = pipe.process(frame)
        timings.append(info)
        line = "%-28s sınıf=%-8s yöntem=%-22s tespit=%3d  %6.1f ms" % (
            name, info["class"], dict(info["methods"]), len(boxes), info["total_ms"])
        print(line)
        lines.append(line)
        det_rows += [(name, *map(float, b), float(s)) for b, s in zip(boxes, scores)]
        cv2.imencode(".jpg", draw(frame, boxes, scores, info))[1].tofile(
            os.path.join(out_dir, os.path.splitext(name)[0] + ".jpg"))

    if not timings:
        print("Kaynakta kare bulunamadı: %s" % args.source)
        sys.exit(1)

    with open(os.path.join(out_dir, "detections.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["kare", "x1", "y1", "x2", "y2", "skor"])
        w.writerows(det_rows)

    print()
    print("Kare: %d   Toplam tespit: %d   Model: %s   İyileştirme: %s"
          % (len(timings), len(det_rows), os.path.basename(args.weights), args.enhance))
    summarize(timings)
    with open(os.path.join(out_dir, "ozet.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n\n")
        f.write("Kare: %d\nToplam tespit: %d\nModel: %s\nİyileştirme: %s\nGüven eşiği: %.2f\n"
                % (len(timings), len(det_rows), args.weights, args.enhance, conf))
    print("\nÇıktılar: %s" % out_dir)


if __name__ == "__main__":
    main()
