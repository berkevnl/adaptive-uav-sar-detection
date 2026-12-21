"""Kural tabanlı iyileştirme seçimi: her kare için Fast DCP, LAB-CLAHE ya da işlem yok.

Akış (her kare için):
  1. analyze()    -> dört ölçüt (analyze.py)
  2. kural        -> kare "net", "sis" ya da "karanlik" mı? (tek karelik ham karar)
  3. histerezis   -> sınıf, ancak 5 ardışık karede aynı kalırsa DEĞİŞİR (yöntem titremesin diye)
  4. iyileştirme  -> sis ise Fast DCP, karanlık ise LAB-CLAHE, net ise hiçbiri
  5. denetim      -> iyileştirme kenar enerjisini artırmadıysa kare HAM olarak kullanılır

Kullanım:
    selector = EnhancementSelector()
    for frame in video:
        out, info = selector.process(frame)   # out: YOLO'ya verilecek kare

Büyük karelerde (karo başına işleme) iki adım ayrı kullanılır: kare için `decide` bir kez,
her karo için `apply_method` (pipeline.py böyle yapar).
"""
import cv2
import numpy as np

from imgproc.analyze import analyze
from imgproc.enhance import fast_dcp, lab_clahe

# Eşikler evaluation/tune_thresholds.py ile doğrulama setinde arandı (scripts/evaluation/thresholds.json).
# Sentetik bozulmayla ayarlandı; değiştirirsen tune_thresholds.py'yi yeniden çalıştır.
THRESHOLDS = {
    "t_haze": 0.21,   # dark >= t_haze  -> sis
    "t_black": 0.06,  # low <= t_black  -> karanlık
}
HYSTERESIS_FRAMES = 5   # öneri formu: yöntem değişimi için >= 5 ardışık kare
EDGE_MIN_RATIO = 1.0    # iyileştirilmiş / ham kenar enerjisi bunun altındaysa ham kare kullanılır

NET, HAZE, DARK = "net", "sis", "karanlik"


def classify_frame(features, thr=THRESHOLDS):
    """Tek bir karenin ölçütlerinden sınıf kararı. tune_thresholds.classify ile aynı kuraldır
    (orada diziler için, burada tek kare için yazıldı)."""
    if features["dark"] >= thr["t_haze"]:
        return HAZE
    if features["low"] <= thr["t_black"]:
        return DARK
    return NET


def edge_energy(img):
    """Ortalama Sobel gradyan büyüklüğü (160x120 gri üzerinde). Kenar/detay miktarının ölçüsü."""
    small = cv2.resize(img, (160, 120), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32) * (1.0 / 255.0)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1)
    return float(np.mean(np.hypot(gx, gy)))


def apply_method(img, cls, edge_min_ratio=EDGE_MIN_RATIO):
    """Sınıfa uygun iyileştirmeyi uygular. (çıktı, yöntem adı, geri alındı mı) döndürür.

    Kalite denetimi: iyileştirme kenar enerjisini artırmadıysa zarar vermiş sayılır
    ve ham görüntü döndürülür. edge_min_ratio = 0 denetimi kapatır.
    """
    if cls == HAZE:
        out, method = fast_dcp(img), "fast_dcp"
    elif cls == DARK:
        out, method = lab_clahe(img), "lab_clahe"
    else:
        return img, "yok", False
    if edge_energy(out) < edge_min_ratio * edge_energy(img):
        return img, "yok", True
    return out, method, False


class EnhancementSelector:
    """Kareleri sırayla işler. Histerezis için önceki karelerin durumunu tutar,
    bu yüzden her video için ayrı bir nesne kullanılmalıdır."""

    def __init__(self, thr=THRESHOLDS, hysteresis=HYSTERESIS_FRAMES, edge_min_ratio=EDGE_MIN_RATIO):
        self.thr = thr
        self.hysteresis = hysteresis
        self.edge_min_ratio = edge_min_ratio
        self.state = None        # şu an geçerli sınıf (ilk kareden önce yok)
        self.candidate = None    # state'ten farklı görülen sınıf
        self.streak = 0          # aday sınıfın kaç ardışık karedir görüldüğü

    def _stable_class(self, raw):
        """Histerezis: sınıf değişimi için aynı yeni sınıfın ardışık `hysteresis` kare görülmesi gerekir."""
        if self.state is None:           # ilk kare: geçmiş yok, doğrudan kabul et
            self.state = raw
        elif raw == self.state:          # değişiklik yok, aday sıfırlanır
            self.candidate, self.streak = None, 0
        else:                            # farklı sınıf görüldü
            self.streak = self.streak + 1 if raw == self.candidate else 1
            self.candidate = raw
            if self.streak >= self.hysteresis:
                self.state, self.candidate, self.streak = raw, None, 0
        return self.state

    def decide(self, frame):
        """Analiz + kural + histerezis. İyileştirme uygulamaz; karar bilgisini döndürür."""
        features = analyze(frame)
        raw = classify_frame(features, self.thr)
        return {"raw_class": raw, "class": self._stable_class(raw), **features}

    def process(self, frame):
        """Kareyi analiz et, yöntemi seç, uygula. (çıktı kare, bilgi sözlüğü) döndürür."""
        info = self.decide(frame)
        out, method, reverted = apply_method(frame, info["class"], self.edge_min_ratio)
        info.update(method=method, reverted=reverted)
        return out, info
