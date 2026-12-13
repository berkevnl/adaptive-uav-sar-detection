"""Evaluates trained models on the validation subsets.

Usage: python evaluate.py --data <dataset> --work <temp_dir> --out <results.csv>
          --model yolo26s=<best.pt> --model yolo26n=<best.pt>
The dataset is only read. The validation split is copied to a temporary work directory
so that Ultralytics cache files are not written into the dataset.
"""
import argparse
import csv
import os
import shutil

from ultralytics import YOLO

CONDITIONS = (None, "temiz", "sis_iyi", "karanlik_iyi", "sis_ham", "karanlik_ham")
SOURCES = (("sard", "sard"), ("her", "heridal"))


def build_subsets(data, work):
    """Creates one image list and one dataset YAML per validation subset. Returns (name, yaml, count)."""
    root = os.path.join(os.path.abspath(work), "dataset").replace("\\", "/")
    for kind in ("images", "labels"):
        shutil.copytree(os.path.join(data, kind, "val"), os.path.join(root, kind, "val"),
                        dirs_exist_ok=True)
    with open(os.path.join(data, "manifest.csv"), encoding="utf-8") as f:
        val = [r for r in csv.DictReader(f) if r["bolme"] == "val"]
    selections = [("genel", val)]  # "genel" = overall
    for source, name in SOURCES:
        for cond in CONDITIONS:
            sel = [r for r in val if r["kaynak"] == source and cond in (None, r["kosul"])]
            if sel:  # temiz veri setinde koşullar eksik olabilir; boş alt küme oluşturulmaz
                selections.append(("%s_%s" % (name, cond or "tumu"), sel))
    subsets = []
    for name, sel in selections:
        listing = "%s/%s.txt" % (root, name)
        with open(listing, "w", encoding="utf-8") as f:
            f.writelines("%s/images/val/%s.jpg\n" % (root, r["dosya"]) for r in sel)
        yaml = "%s/%s.yaml" % (root, name)
        with open(yaml, "w", encoding="utf-8") as f:
            f.write("path: %s\ntrain: images/val\nval: %s\nnames:\n  0: human\n" % (root, listing))
        subsets.append((name, yaml, len(sel)))
    return subsets


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for arg in ("--data", "--work", "--out"):
        ap.add_argument(arg, required=True)
    ap.add_argument("--model", action="append", required=True, help="name=path")
    args = ap.parse_args()
    subsets = build_subsets(args.data, args.work)
    results = []
    for spec in args.model:
        name, path = spec.split("=", 1)
        model = YOLO(path)
        for subset, yaml, count in subsets:
            m = model.val(data=yaml, imgsz=640, batch=16, workers=0, plots=False,
                          verbose=False, project=os.path.abspath(args.work), name="val",
                          exist_ok=True)
            results.append(dict(model=name, altkume=subset, goruntu=count,
                                precision=round(m.box.mp, 4), recall=round(m.box.mr, 4),
                                mAP50=round(m.box.map50, 4), mAP50_95=round(m.box.map, 4),
                                cikarim_ms=round(m.speed["inference"], 2)))
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, results[0].keys())
        w.writeheader()
        w.writerows(results)
    print("RESULTS")
    for r in results:
        print("%-8s %-22s n=%-4d P=%.3f R=%.3f mAP50=%.3f mAP50-95=%.3f ms=%.1f" % (
            r["model"], r["altkume"], r["goruntu"], r["precision"], r["recall"],
            r["mAP50"], r["mAP50_95"], r["cikarim_ms"]))


if __name__ == "__main__":
    main()
