"""results/external/kareler/<sis>/*.json ölçümlerinden özet sayıları (olcumler.json) ve dört grafiği üretir. GPU gerekmez.

Kullanım (proje kökünden): python scripts/evaluation/external_charts.py
Çıktılar results/external/ altına yazılır.
farkli_sis: eğitimdekinden farklı üretilen sis, ana sonuç. ayni_sis: eğitimdeki üretici, kıyas için.
Güven aralıkları: görüntüler yeniden örneklenir; model başına 1000 tur, model farkı için 2000 eşli tur.
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "results", "external")
OURS, CONF = "bizim_yolo26n", 0.25
LABELS = {OURS: "AeroHumaze (bizim)", "aerialperson_l": "AerialPerson-l", "aerialperson_n": "AerialPerson-n",
          "yehort_n_1280": "yehort-n (1280)", "yehort_n_640": "yehort-n (640)", "cvit": "cvit"}
LEVELS = {"temiz": "Temiz", "hafif": "Hafif sis", "orta": "Orta sis", "yogun": "Yoğun sis"}
SUBSETS = {"tumu": None, "temiz": ("temiz",), "sisli": ("hafif", "orta", "yogun"), "hafif": ("hafif",),
           "orta": ("orta",), "yogun": ("yogun",), "insansiz": ("insansiz",)}

NAVY, SLATE, GRID, BLUE, GRAY = "#1e293b", "#475569", "#e2e8f0", "#2563eb", "#94a3b8"
LIGHT_BLUE, LIGHT_GRAY = "#bfdbfe", "#dbe2ea"
HALO = dict(facecolor="white", edgecolor="none", pad=1.5)   # yazının altındaki ızgarayı kapatır
plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 11, "text.color": NAVY,
                     "axes.edgecolor": GRID, "axes.labelcolor": SLATE, "xtick.color": SLATE, "ytick.color": NAVY,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True})


# ---------------------------------------------------------------- ölçütler
class Run:
    """Bir modelin bir ölçekteki sonucu; kareler ağırlıklandırılarak hızlı yeniden örnekleme yapılır."""

    def __init__(self, frames, groups=None):
        frames = [f for f in frames if groups is None or f["grup"] in groups]
        self.n = len(frames)
        self.gt = np.array([f["n_gt"] for f in frames])
        score = np.concatenate([np.array(f["skor"], float) for f in frames])
        tp = np.concatenate([np.array(f["dogru"], float) for f in frames])
        idx = np.concatenate([np.full(len(f["skor"]), i) for i, f in enumerate(frames)]).astype(int)
        order = np.argsort(-score, kind="stable")
        self.score, self.tp, self.idx = score[order], tp[order], idx[order]

    def ap(self, counts=None):
        w = np.ones(len(self.tp)) if counts is None else counts[self.idx].astype(float)
        n_gt = self.gt.sum() if counts is None else (counts * self.gt).sum()
        hits = np.cumsum(w * self.tp)
        prec = np.maximum.accumulate((hits / np.maximum(np.cumsum(w), 1e-9))[::-1])[::-1]
        return float(np.sum(w * self.tp * prec) / max(n_gt, 1))

    def boot(self, rounds):
        rng = np.random.default_rng(42)
        return np.array([self.ap(np.bincount(rng.integers(0, self.n, self.n), minlength=self.n))
                         for _ in range(rounds)])

    def point(self):
        keep = self.score >= CONF
        hit, fp, n_gt = self.tp[keep].sum(), (1 - self.tp[keep]).sum(), self.gt.sum()
        rec, pre = hit / max(n_gt, 1), hit / max(hit + fp, 1)
        return dict(bulunan=int(hit), recall=rec, precision=pre, f1=2 * rec * pre / max(rec + pre, 1e-9),
                    yanlis_alarm=fp / self.n)


def interval(values):
    return [float(v) for v in np.percentile(values, [2.5, 97.5])]


def load(fog):
    return {n: json.load(open(os.path.join(OUT, "kareler", fog, n + ".json"), encoding="utf-8")) for n in LABELS}


def summarise(frames):
    out = {}
    for n, by_scale in frames.items():
        out[n] = {"olcek": {}}
        for scale, fr in by_scale.items():
            run = Run(fr)
            out[n]["olcek"][scale] = dict(mAP50=run.ap(), ga=interval(run.boot(1000)), **run.point(),
                                          alt_kume={k: Run(fr, g).ap() for k, g in SUBSETS.items() if k != "insansiz"},
                                          yanlis_alarm_insansiz=Run(fr, SUBSETS["insansiz"]).point()["yanlis_alarm"])
        out[n]["en_iyi"] = max(out[n]["olcek"], key=lambda s: out[n]["olcek"][s]["mAP50"])
    for n in LABELS:                      # bizim model özgün boyutta, rakip kendi en iyi ölçeğinde
        if n == OURS:
            continue
        out[n]["fark"] = {}
        for k in ("tumu", "temiz", "sisli"):
            ours, other = (Run(frames[m][s], SUBSETS[k]) for m, s in ((OURS, "1.00"), (n, out[n]["en_iyi"])))
            out[n]["fark"][k] = dict(fark=ours.ap() - other.ap(), ga=interval(ours.boot(2000) - other.boot(2000)))
    return out


# ---------------------------------------------------------------- grafikler
def tr(value, digits=2):
    return ("%.*f" % (digits, value)).replace(".", ",")


def heading(fig, title, subtitle):
    """Başlık ve alt başlık, şeklin sol kenarına hizalı."""
    h = fig.get_figheight()
    fig.text(0.02, 1 - 0.18 / h, title, fontsize=15, fontweight="bold", va="top")
    fig.text(0.02, 1 - 0.52 / h, subtitle, fontsize=10.5, color=SLATE, va="top")


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), dpi=200, facecolor="white")
    plt.close(fig)


def color(n):
    return BLUE if n == OURS else GRAY


def bold_ours(texts, order):
    texts[order.index(OURS)].set_fontweight("bold")


def chart_overall(res, order):
    fig, ax = plt.subplots(figsize=(10, 4.8))
    fig.subplots_adjust(left=0.205, right=0.96, top=0.80, bottom=0.05)
    heading(fig, "AeroHumaze, eğitimde görmediği siste de önde",
            "Farklı sisli test kümesinde mAP50, yüksek daha iyi. Her model kendi en iyi ölçeğinde.")
    for i, n in enumerate(order):
        v = res[n]["olcek"][res[n]["en_iyi"]]["mAP50"]
        ax.barh(i, v, 0.56, color=color(n))
        ax.text(v + 0.01, i, tr(v, 3), va="center", fontsize=13, fontweight="bold" if n == OURS else "normal")
    ax.set_yticks(range(len(order)), [LABELS[n] for n in order], fontsize=12)
    bold_ours(ax.get_yticklabels(), order)
    ax.invert_yaxis()
    ax.set_xlim(0, 0.8)
    ax.set_xticks([])
    ax.tick_params(length=0)
    ax.spines["bottom"].set_visible(False)
    ax.spines["left"].set_color(GRAY)
    save(fig, "genel_map50.png")


def chart_fog(res, order):
    fig, axes = plt.subplots(1, 4, figsize=(12, 4.9), sharey=True)
    fig.subplots_adjust(left=0.155, right=0.985, top=0.74, bottom=0.07, wspace=0.10)
    heading(fig, "Hafif ve orta siste AeroHumaze önde, yoğun siste değil",
            "Sis düzeyine göre mAP50. Her model genelde en iyi olduğu ölçekte.")
    counts = {"temiz": 10, "hafif": 11, "orta": 11, "yogun": 8}
    for ax, (key, title) in zip(axes, LEVELS.items()):
        for i, n in enumerate(order):
            v = res[n]["olcek"][res[n]["en_iyi"]]["alt_kume"][key]
            ax.barh(i, v, 0.56, color=color(n))
            ax.text(v + 0.02, i, tr(v, 3), va="center", fontsize=11, fontweight="bold" if n == OURS else "normal")
        ax.set_title(title, loc="left", fontsize=12, fontweight="bold", color=NAVY, pad=20)
        ax.text(0, 1.025, "%d görüntü" % counts[key], transform=ax.transAxes, fontsize=9.5, color=SLATE)
        ax.set_xlim(0, 1.02)
        ax.set_xticks([])
        ax.tick_params(length=0)
        ax.spines["bottom"].set_visible(False)
        ax.spines["left"].set_color(GRAY)
    axes[0].set_yticks(range(len(order)), [LABELS[n] for n in order])
    bold_ours(axes[0].get_yticklabels(), order)
    axes[0].invert_yaxis()
    save(fig, "sis_duzeyi_map50.png")


def chart_operating(res, order):
    # etiketin noktaya göre yeri: (yatay, dikey) piksel; birbirine yakın noktalar çakışmasın diye elle verildi
    place = {"aerialperson_l": (-13, 8), "yehort_n_1280": (10, -24), "yehort_n_640": (-13, 0)}
    fig, ax = plt.subplots(figsize=(10, 5.6))
    fig.subplots_adjust(left=0.085, right=0.96, top=0.82, bottom=0.12)
    heading(fig, "En çok insanı AeroHumaze buluyor",
            "Güven eşiği 0,25. Her model kendi en iyi ölçeğinde. Sol üst köşe daha iyi.")
    for n in order:
        m = res[n]["olcek"][res[n]["en_iyi"]]
        x, y = m["yanlis_alarm"], 100 * m["recall"]
        dx, dy = place.get(n, (13, 0))
        ax.plot(x, y, "o", ms=15 if n == OURS else 11, color=color(n), mec="white", mew=2, zorder=4)
        ax.annotate("%s\n%d / 196 insan" % (LABELS[n], m["bulunan"]), (x, y), xytext=(dx, dy),
                    textcoords="offset points", va="center", ha="right" if dx < 0 else "left", fontsize=11,
                    linespacing=1.35, bbox=HALO, fontweight="bold" if n == OURS else "normal")
    ax.set_xlim(0, 2.5)
    ax.set_ylim(0, 100)
    ax.set_xticks(np.arange(0, 2.6, 0.5), [tr(v, 1) for v in np.arange(0, 2.6, 0.5)])
    ax.set_yticks(range(0, 101, 20), ["%%%d" % v for v in range(0, 101, 20)])
    ax.set_xlabel("Görüntü başına yanlış alarm (düşük daha iyi)")
    ax.set_ylabel("Bulunan insan oranı, recall (yüksek daha iyi)")
    ax.grid(color=GRID)
    ax.tick_params(length=0, pad=7)
    save(fig, "recall_yanlis_alarm.png")


def chart_fog_change(same, new, order):
    """Aynı sahneler, yalnızca sis üretimi farklı: sisli 30 görüntüde mAP50."""
    fig, ax = plt.subplots(figsize=(10, 5.6))
    fig.subplots_adjust(left=0.205, right=0.96, top=0.76, bottom=0.04)
    heading(fig, "Sis üretimi değişince AeroHumaze modelinin avantajı azalıyor",
            "Aynı 30 sisli görüntü, yalnızca eklenen sis farklı. mAP50, yüksek daha iyi.")
    for i, n in enumerate(order):
        for dy, res, c in ((-0.2, same, LIGHT_BLUE if n == OURS else LIGHT_GRAY), (0.2, new, color(n))):
            v = res[n]["olcek"][new[n]["en_iyi"]]["alt_kume"]["sisli"]
            ax.barh(i + dy, v, 0.36, color=c)
            ax.text(v + 0.008, i + dy, tr(v, 3), va="center", fontsize=11,
                    fontweight="bold" if n == OURS else "normal")
    ax.set_yticks(range(len(order)), [LABELS[n] for n in order], fontsize=12)
    bold_ours(ax.get_yticklabels(), order)
    ax.invert_yaxis()
    ax.set_xlim(0, 0.8)
    ax.set_xticks([])
    ax.tick_params(length=0)
    ax.spines["bottom"].set_visible(False)
    ax.spines["left"].set_color(GRAY)
    keys = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (LIGHT_GRAY, GRAY)]
    ax.legend(keys, ["Açık ton: eğitimdeki sis üretimi", "Koyu ton: farklı sis üretimi"], loc="lower left",
              bbox_to_anchor=(-0.01, 1.0), ncol=2, frameon=False)
    save(fig, "sis_degisimi.png")


def main():
    data = {fog: load(fog) for fog in ("farkli_sis", "ayni_sis")}
    out = {fog: summarise(frames) for fog, frames in data.items()}
    res, same = out["farkli_sis"], out["ayni_sis"]
    for n in LABELS:                      # aynı ölçek, aynı kareler; yalnızca sis farklı
        a, b = (Run(data[f][n][res[n]["en_iyi"]], SUBSETS["sisli"]) for f in ("farkli_sis", "ayni_sis"))
        res[n]["sis_degisimi"] = dict(fark=a.ap() - b.ap(), ga=interval(a.boot(2000) - b.boot(2000)))
    with open(os.path.join(OUT, "olcumler.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    order = sorted(res, key=lambda n: res[n]["olcek"][res[n]["en_iyi"]]["mAP50"], reverse=True)
    chart_overall(res, order)
    chart_fog(res, order)
    chart_operating(res, order)
    chart_fog_change(same, res, order)
    for n in order:
        m = res[n]["olcek"][res[n]["en_iyi"]]
        print("%-15s ölçek %s mAP50 %.3f recall %.3f" % (n, res[n]["en_iyi"], m["mAP50"], m["recall"]))


if __name__ == "__main__":
    main()
