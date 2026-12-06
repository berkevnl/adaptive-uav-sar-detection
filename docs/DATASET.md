# Veri seti

Tek sınıf (`human`), YOLO biçimi, 640×640 karolar. Veri seti ve karolar repoda yoktur (`.gitignore`); manifest: [manifest.csv](manifest.csv).

## Özet

| Bölme | Karo | SARD | HERIDAL | İnsansız karo | Kutu |
|---|---|---|---|---|---|
| train | 2.750 | 1.500 | 1.250 | 275 | 4.280 |
| val | 550 | 300 | 250 | 55 | 673 |

## Koşullar

Her karo tek bir koşulda kullanılır. Örnekler: [conditions.jpg](conditions.jpg).

| Koşul | Açıklama | train | val |
|---|---|---|---|
| temiz | bozulmasız | 1.210 | 242 |
| sis-iyi | sentetik sis + Fast DCP | 550 | 110 |
| karanlik-iyi | sentetik karanlık + LAB-CLAHE | 550 | 110 |
| sis-ham | iyileştirilmemiş sis | 220 | 44 |
| karanlik-ham | iyileştirilmemiş karanlık | 220 | 44 |

Sentetik bozulma karolamadan sonra uygulanır:
- **Sis (Koschmieder):** `I = J·t + A·(1−t)`, t = 0,3–0,8, A = 0,8–1,0
- **Düşük ışık:** gama 2–4, ardından Poisson (foton 200–1000) ve Gauss (σ 0,005–0,02) gürültüsü

## Karolama
- HERIDAL görüntüleri 4000×3000'den 3000×2250'ye küçültülür; SARD 1920×1080 olarak kullanılır.
- İnsanlı karo bir kişiyi tam içerir; diğer kutuların en az %60'ı içeride ya da tamamen dışarıdadır.
- İnsansız karo hiçbir kutuyla kesişmez (16 piksel pay) ve yalnızca etiketli görüntülerden alınır.

## Bölme (sızıntı önleme)
- **SARD:** kareler ardışık videodur; doğrulama, 892–1336 numaralı ardışık kare bloğudur.
- **HERIDAL:** doğrulama, eğitimde hiç kullanılmayan konum kodlarından oluşur: BLA, BRS, CAP, RAK, SB.
- Üretim betiği, eğitim ve doğrulama kaynakları arasında içerik benzerliğini denetler (en yüksek: SARD 0,824, HERIDAL 0,561; sınır 0,95).

## Öneriden sapmalar
1. HERIDAL'da 561 eğitim görüntüsünün etiketi boş; en az birinde insan olduğu görüldü. Tümü dışlandı.
2. HERIDAL'ın 101 test görüntüsü dışlandı; 65'i eğitim görüntülerinin birebir kopyası.
3. HERIDAL'da 985 görüntü kullanıldı (train 820, val 165); 515 görüntüden iki ayrık karo alındı.
4. SARD'ın hazır bölmesi yerine ardışık kare bloğu kullanıldı: 1.973 kare (öneride 1.981). Altı sınıfın tamamı `human` yapıldı.

## Adlandırma
`<kaynak>_<bölme>_<koşul>_<tür>_<sıra>`, örnek: `heridal_val_sis-iyi_insanli_0042`. `tür`: `insanli` veya `insansiz`. Orijinal dosya adı, karo konumu ve bozulma parametreleri `manifest.csv` içindedir.

## Sınırlılıklar
- SARD ardışık video olduğundan aynı bölmede çok benzer karolar vardır.
- Etiketler gözle ve örneklemeyle kontrol edildi; tamamı tek tek incelenmedi.
- Bazı kişiler ağır örtülüdür.
- Lisanslar: HERIDAL ve SARD kendi lisanslarına tabidir; WiSARD ve Cyprus verileri eğitimde kullanılmadan önce lisans teyidi gerektirir.
