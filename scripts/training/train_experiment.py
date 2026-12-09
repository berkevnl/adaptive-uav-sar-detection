"""Trains one experiment, evaluates it on every validation subset, and writes its model folder.

Usage:
  python train_experiment.py --data <dataset> --work <work_dir> --out <experiment/model>
      --model yolo26n --title "E0 ..." --change "..." [--ref <results.csv>] [--set key=value]
      [--heridal <voc> --sard <sard>]   (if given, the DCP/CLAHE effect is measured on the same images)

An interrupted run resumes when the same command is started again. The dataset is only read.
"""
import argparse
import collections
import csv
import ctypes
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # scripts/ root

from evaluation import analyze_errors  # noqa: E402
from evaluation import evaluate  # noqa: E402
from data import prepare_dataset as prep  # noqa: E402

DONE_MARKER = "BITTI"
READY_MARKER = "hazir"

BASE_ARGS = dict(
    imgsz=640, epochs=100, patience=20, batch=16, seed=42, workers=4, device=0,
    optimizer="auto", mosaic=1.0, close_mosaic=10, fliplr=0.5, flipud=0.0, scale=0.5,
    translate=0.1, degrees=0.0, mixup=0.0, hsv_h=0.015, hsv_s=0.7, hsv_v=0.4,
)
KEY_SUBSETS = ("genel", "sard_temiz", "heridal_temiz", "sard_karanlik_iyi",
               "sard_karanlik_ham", "heridal_karanlik_iyi", "heridal_karanlik_ham")


def keep_awake(on):
    """Prevents Windows from sleeping while this process runs."""
    if os.name == "nt":
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001 if on else 0x80000000)


def working_copy(data, work):
    """Trains on a copy so that Ultralytics cache files are not written into the dataset."""
    root = os.path.join(os.path.abspath(work), "dataset").replace("\\", "/")
    if not os.path.exists(root + "/" + READY_MARKER):
        shutil.copytree(data, root, dirs_exist_ok=True)
        open(root + "/" + READY_MARKER, "w").close()
    yaml = root + "/egitim.yaml"
    with open(yaml, "w", encoding="utf-8") as f:
        f.write("path: %s\ntrain: images/train\nval: images/val\nnames:\n  0: human\n" % root)
    return root, yaml


def train_gap_sets(root):
    """Training-vs-validation gap: 200 clean training tiles per source."""
    with open(root + "/manifest.csv", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["bolme"] == "train" and r["kosul"] == "temiz"]
    out = []
    for source, name in evaluate.SOURCES:
        sub = [r for r in rows if r["kaynak"] == source]
        idx = prep.rng_for("gap", source).choice(len(sub), 200, replace=False)
        listing = "%s/egitim_%s.txt" % (root, name)
        with open(listing, "w", encoding="utf-8") as f:
            f.writelines("%s/images/train/%s.jpg\n" % (root, sub[i]["dosya"]) for i in idx)
        yaml = listing[:-4] + ".yaml"
        with open(yaml, "w", encoding="utf-8") as f:
            f.write("path: %s\ntrain: images/train\nval: %s\nnames:\n  0: human\n" % (root, listing))
        out.append(("egitim_%s_temiz" % name, yaml, 200))
    return out


def paired_sets(args):
    """Every validation tile in all five conditions, so the enhancement effect is measured on the same images."""
    base = os.path.join(args.work, "paired")
    names = [(src, cond) for src in ("sard", "her") for cond in prep.CONDITIONS]
    if not os.path.exists(os.path.join(base, READY_MARKER)):
        with open(os.path.join(args.data, "manifest.csv"), encoding="utf-8") as f:
            val = [r for r in csv.DictReader(f) if r["bolme"] == "val"]
        variants = collections.defaultdict(list)
        for r, clean, labels in analyze_errors.clean_crops(val, args):
            for cond in prep.CONDITIONS:
                rng = prep.rng_for("paired", cond.split("_")[0], r["dosya"])
                img, _ = prep.apply_condition(clean.copy(), cond, rng)
                variants[(r["kaynak"], cond)].append((r["dosya"], img, labels))
        for key in names:
            analyze_errors.write_set(base, "%s_%s" % key, variants[key])
        open(os.path.join(base, READY_MARKER), "w").close()
    return [("esli_%s_%s" % (dict(evaluate.SOURCES)[src], cond),
             os.path.join(base, "%s_%s" % (src, cond), "set.yaml"),
             300 if src == "sard" else 250) for src, cond in names]


def paired_doc(get, ref):
    """Markdown table: effect of haze/dark degradation and of DCP/CLAHE on the same images."""
    lines = ["", "## DCP / CLAHE etkisi (ayni val goruntuleri, mAP50)", "",
             "| kaynak | temiz | sis ham -> DCP | DCP katkisi | karanlik ham -> CLAHE | CLAHE katkisi |",
             "|---|---|---|---|---|---|"]
    for name in ("sard", "heridal"):
        def val(table, cond):
            return float(table["esli_%s_%s" % (name, cond)]["mAP50"])
        for label, table in ((name, get), (name + " (referans)", ref)):
            if "esli_%s_temiz" % name not in table:
                continue
            a, b, c, d = (val(table, k) for k in ("sis_ham", "sis_iyi", "karanlik_ham", "karanlik_iyi"))
            lines.append("| %s | %.3f | %.3f -> %.3f | %+.3f | %.3f -> %.3f | %+.3f |" % (
                label, val(table, "temiz"), a, b, b - a, c, d, d - c))
    return lines


def read_results(path, model):
    with open(path, encoding="utf-8") as f:
        return {r["altkume"]: r for r in csv.DictReader(f) if r["model"] == model}


def best_epoch(csv_path):
    """Returns (number of epochs, best epoch by mAP50-95, training minutes)."""
    with open(csv_path) as f:
        rows = list(csv.DictReader(f))
    best = max(rows, key=lambda r: float(r["metrics/mAP50-95(B)"]))
    return len(rows), int(float(best["epoch"])), float(rows[-1]["time"]) / 60


def write_doc(args, train_args, results, run, version, device):
    """Writes the experiment README."""
    epochs, best, minutes = best_epoch(os.path.join(run, "results.csv"))
    ref = read_results(args.ref, args.model) if args.ref else {}
    get = {r["altkume"]: r for r in results}
    lines = ["# %s — %s" % (args.title, args.model), "", "## Bu denemede ne degisti",
             args.change, "", "## Ayarlar", "- Veri: `%s`" % args.data,
             "- Donanim: %s, Ultralytics %s" % (device, version),
             "- " + ", ".join("%s=%s" % kv for kv in sorted(train_args.items())),
             "", "## Egitim", "- %d epoch, en iyi epoch %d, egitim suresi ~%.0f dk (son oturum)" % (
                 epochs, best, minutes),
             "", "## Sonuclar (best.pt)", ""]
    if ref:
        lines += ["Referans: `%s`" % args.ref, "",
                  "| alt kume | precision | recall | mAP50 | mAP50-95 | referans mAP50 | fark mAP50 | fark recall |",
                  "|---|---|---|---|---|---|---|---|"]
    else:
        lines += ["| alt kume | precision | recall | mAP50 | mAP50-95 |", "|---|---|---|---|---|"]
    for r in results:
        row = "| %s | %.3f | %.3f | %.3f | %.3f |" % (
            r["altkume"], r["precision"], r["recall"], r["mAP50"], r["mAP50_95"])
        if ref:
            old = ref.get(r["altkume"])
            row += (" %.3f | %+.3f | %+.3f |" % (
                float(old["mAP50"]), r["mAP50"] - float(old["mAP50"]),
                r["recall"] - float(old["recall"]))) if old else " - | - | - |"
        lines.append(row)
    lines += ["", "## Egitim-val farki (temiz, mAP50)"]
    for name in ("sard", "heridal"):
        lines.append("- %s: egitim %.3f / val %.3f" % (
            name, get["egitim_%s_temiz" % name]["mAP50"], get["%s_temiz" % name]["mAP50"]))
    if ref:
        lines += ["", "## Belirgin degisimler (|fark| >= 0.03)"]
        found = ["- %s: mAP50 %+.3f" % (k, get[k]["mAP50"] - float(ref[k]["mAP50"]))
                 for k in KEY_SUBSETS
                 if k in ref and abs(get[k]["mAP50"] - float(ref[k]["mAP50"])) >= 0.03]
        lines += found or ["- Ana alt kumelerde yok."]
    if "esli_sard_temiz" in get:
        lines += paired_doc(get, ref)
    readme = os.path.join(args.out, "README.md")
    heading, notes = "## Ise yarayan bulgular", "\n_Deney incelendikten sonra doldurulacak._\n"
    if os.path.exists(readme):  # findings written by hand during a re-measurement are kept
        with open(readme, encoding="utf-8") as f:
            old = f.read()
        if heading in old:
            notes = old.split(heading, 1)[1]
    lines += ["", heading + notes.rstrip(), ""]
    with open(readme, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for arg in ("--data", "--work", "--out", "--model", "--title", "--change"):
        ap.add_argument(arg, required=True)
    for arg in ("--ref", "--heridal", "--sard"):
        ap.add_argument(arg)
    ap.add_argument("--set", action="append", default=[], help="training argument: key=value")
    args = ap.parse_args()
    for name in ("data", "work", "out", "ref", "heridal", "sard"):
        if getattr(args, name):
            setattr(args, name, os.path.abspath(getattr(args, name)))

    import torch
    import ultralytics
    from ultralytics import YOLO
    assert torch.cuda.is_available(), "No GPU found"

    train_args = dict(BASE_ARGS)
    for item in args.set:
        key, value = item.split("=", 1)
        train_args[key] = type(train_args.get(key, 0.0))(value)

    os.makedirs(args.out, exist_ok=True)
    os.makedirs(args.work, exist_ok=True)
    root, yaml = working_copy(args.data, args.work)
    os.chdir(args.work)  # downloaded pretrained weights stay in the work directory
    run = os.path.join(args.out, "egitim")
    last, done = os.path.join(run, "weights", "last.pt"), os.path.join(run, DONE_MARKER)

    keep_awake(True)
    try:
        if not os.path.exists(done):
            if os.path.exists(last):
                YOLO(last).train(resume=True)
            else:
                YOLO(args.model + ".pt").train(data=yaml, project=args.out, name="egitim",
                                               exist_ok=True, **train_args)
            open(done, "w").close()

        subsets = evaluate.build_subsets(args.data, args.work) + train_gap_sets(root)
        if args.heridal and args.sard:
            subsets += paired_sets(args)
        model = YOLO(os.path.join(run, "weights", "best.pt"))
        results = []
        for subset, subset_yaml, count in subsets:
            m = model.val(data=subset_yaml, imgsz=train_args["imgsz"], batch=16, workers=0,
                          plots=False, verbose=False, device=0,
                          project=os.path.join(args.work, "val"), name="val", exist_ok=True)
            results.append(dict(model=args.model, altkume=subset, goruntu=count,
                                precision=round(float(m.box.mp), 4),
                                recall=round(float(m.box.mr), 4),
                                mAP50=round(float(m.box.map50), 4),
                                mAP50_95=round(float(m.box.map), 4),
                                cikarim_ms=round(m.speed["inference"], 2)))
        with open(os.path.join(args.out, "metrics.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, results[0].keys())
            w.writeheader()
            w.writerows(results)
        write_doc(args, train_args, results, run, ultralytics.__version__,
                  torch.cuda.get_device_name(0))
        print("EXPERIMENT COMPLETE")
    finally:
        keep_awake(False)


if __name__ == "__main__":
    main()
