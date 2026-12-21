"""Bozulma analizi: bir karenin sisli mi, karanlık mı, net mi olduğunu anlamak için
dört basit ölçüt çıkarır. Bu dosya KARAR VERMEZ, yalnızca ölçer.
Karar select_enhancement.py içindedir.

Girdi: BGR uint8 görüntü (OpenCV formatı). Çıktı: dört sayı içeren sözlük.
Hedef süre: kare başına <= 2 ms (160x120 çözünürlükte çalıştığımız için hızlıdır).
"""
import cv2
import numpy as np

# Analiz her zaman bu küçük boyutta yapılır (öneri formu: 160x120).
# Küçültmek hem hızlandırır hem de ince gürültüyü ortalayarak ölçümü kararlı yapar.
ANALYSIS_SIZE = (160, 120)  # (genişlik, yükseklik)

# Karanlık kanalda yerel minimum için pencere boyutu.
# Tam çözünürlükte 15 piksellik pencere kullanıyoruz (enhance.py DCP["patch"]);
# 640 -> 160 küçültmesi 4 kat olduğu için burada yaklaşık 15/4 ~ 5 alınır.
DARK_PATCH = 5

# Karanlık tespiti için parlaklık dağılımının alt ucuna bakılır: en koyu piksellerin
# yüzde kaçlık dilimi alınsın? %1 küçük siyah nesnelere (koyu kıyafet, gölge) çok duyarlı,
# %5 daha sağlam: nesne karenin %5'ini kaplamıyorsa değeri bozmaz. Doğruluk farkı küçük.
LOW_PERCENTILE = 5

# Sis tespiti için karanlık kanal HARİTASININ hangi yüzdelik dilimine bakılacağı.
# Ortalama almak parlak net sahnelerde (kum, beton) yanılıyordu. Gerçek sis her yerde bir
# taban seviyesi ekler: haritanın en koyu yerleri bile yüksek kalır. Net sahnede ise
# gölgeli ya da bitkili bir bölge haritanın alt ucunu düşük tutar. Alt uç bu yüzden daha ayırıcı.
DARK_PERCENTILE = 5

# Sis yoğunluğu (yalnızca gösterim için; kararı etkilemez). `dark` ölçütü sentetik sis kalınlığıyla
# güçlü ilişkilidir (doğrulama setinde t ile korelasyon -0,94). Eşikler doğrulama setindeki t
# aralıklarının dark medyanlarının ortasından alındı:
#   t 0,6-0,8 -> dark ~0,33 (hafif) | t 0,45-0,6 -> ~0,48 (orta) | t 0,3-0,45 -> ~0,60 (yoğun)
# Test kümesindeki hafif/orta/yoğun grupların medyanları (0,33 / 0,47 / 0,58) aynı yerde çıktı.
FOG_LEVEL_EDGES = (0.40, 0.53)   # dark < 0,40 hafif; < 0,53 orta; üstü yoğun


def fog_level(dark):
    """Sisli kabul edilmiş bir karenin yoğunluk düzeyi: 'hafif', 'orta' ya da 'yoğun'."""
    if dark < FOG_LEVEL_EDGES[0]:
        return "hafif"
    return "orta" if dark < FOG_LEVEL_EDGES[1] else "yoğun"


def analyze(img):
    """Kareyi 160x120'ye küçültüp dört ölçüt döndürür. Hepsi 0-1 aralığındadır.

    mean : ortalama parlaklık. Düşük ışıkta düşer, sisli karede yükselir.
    std  : RMS kontrast (gri değerlerin standart sapması). Sis ve karanlık kontrastı düşürür.
    dark : karanlık kanal haritasının alt %5'lik diliminin değeri (He vd.). Net karede 0'a yakındır,
           sis her yere taban seviyesi eklediği için yükselir.
    low  : parlaklığın alt %5'lik diliminin değeri. Gama karartması gölgeleri de siyaha ezer,
           bu yüzden karanlık karede ~0 olur. Net karede genellikle daha yüksektir.
    """
    small = cv2.resize(img, ANALYSIS_SIZE, interpolation=cv2.INTER_AREA)
    small = small.astype(np.float32) * (1.0 / 255.0)

    # 1) Gri dönüşüm: parlaklık ve kontrast tek kanal üzerinden ölçülür.
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    mean = float(gray.mean())
    std = float(gray.std())

    # 2) Karanlık kanal: her pikselde B, G, R'nin en küçüğü alınır,
    #    sonra küçük bir pencerede yerel minimum (aşındırma) uygulanır.
    #    Sis tüm kanallara aynı beyaz ışığı ekler, bu yüzden minimum bile yükselir.
    per_pixel_min = np.min(small, axis=2)
    kernel = np.ones((DARK_PATCH, DARK_PATCH), np.uint8)
    dark_map = cv2.erode(per_pixel_min, kernel)
    dark = float(np.percentile(dark_map, DARK_PERCENTILE))

    # 3) Alt yüzdelik dilim: karanlığı net kareden ayıran ölçüt (mean tek başına yetmedi).
    low = float(np.percentile(gray, LOW_PERCENTILE))

    return {"mean": mean, "std": std, "dark": dark, "low": low}
