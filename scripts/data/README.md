# Veri seti

> **Bu sayfa:** Eğitim ve doğrulama için kullanılan veri seti (`yeni_dataset`), bağımsız test kümesi, bölme kuralları ve karo üretimi.

## Kısaca

- Eğitim ve doğrulama verisi (`yeni_dataset`) SARD ve HERIDAL karolarından üretildi. Sis sentetik olarak eklendi (bu sürümde karanlık koşulu yok).
- Test kümesi ayrıdır: 50 gerçek İHA görüntüsü, eğitimde hiç kullanılmadı, sis sentetiktir.
- Eğitim ve doğrulama sahne bazında ayrıldı; böylece aynı sahne iki tarafta da görünmez.
- Veri setleri repoda yoktur; kaynakları ve lisansları aşağıda.

---

Tek sınıf (`human`), YOLO biçimi, 640×640 karolar. Veri seti ve karolar repoda **yoktur** (`.gitignore`). Manifest: [manifest.csv](manifest.csv).

---

## Özet

| Bölme | Karo | SARD | HERIDAL | İnsansız karo | Kutu |
|---|---|---|---|---|---|
| train | 2.750 | 1.500 | 1.250 | 275 | 4.280 |
| val | 550 | 300 | 250 | 55 | 673 |

## Koşullar

Her karo tek bir koşulda kullanılır. Örnekler: [conditions.jpg](conditions.jpg).

| Koşul | Açıklama | Train | Val |
|---

## Temiz veri seti (E5, eski deney)

E5 için yalnızca temiz karolardan oluşan ayrı bir küme hazırlandı: `temiz_dataset` (repo dışında, masaüstünde `sgi_datasets/` altında). Karma veri setindeki temiz karolar (SARD ve HERIDAL) ile WiSARD'dan eklenen temiz karolardan oluşur.

| Bölme | Toplam | SARD + HERIDAL (temiz) | WiSARD | İnsanlı | İnsansız |
|---|---|---|---|---|---|
| train | 2.000 | 1.210 | 790 | 1.812 | 188 |
| val | 400 | 242 | 158 | 363 | 37 |

- **WiSARD:** Yalnızca VIS (görünür) görüntüler kullanıldı. Sekans adına göre gruplanıp bölündü; doğrulama sekansları eğitimde görülmedi (`200528_Everson_Mavic_Mini_VIS_0028`, `210417_MtErie_Enterprise_VIS_0003`, `200717_Mission_FLIR_VIS`). Eğitimde karo aralığı 4 kare, doğrulamada 2 kare.
- **Temizlik:** Yalnızca iyileştirme sınıflandırıcısının "net" dediği karolar alındı; sis ya da karanlık karolar dışlandı.
- **Etiketler:** WiSARD etiketleri göz kontrolüyle incelendi. Birkaç kutunun insandan biraz büyük çizildiği görüldü ve kabul edildi. Bir karo (`0679`) insansız kabul edildi.
- **Lisans:** WiSARD kullanımı lisans teyidi bekliyor; E5 yalnızca araştırma amaçlıdır.
- Test kümesi (aşağıda) bu veri setinden ayrıdır ve eğitimde kullanılmaz.

---

## Karolama

- HERIDAL görüntüleri 4000×3000'den 3000×2250'ye küçültülür. SARD 1920×1080 olarak kullanılır.
- İnsanlı karo bir kişiyi tam içerir; diğer kutuların en az %60'ı içeride ya da tamamen dışarıdadır.
- İnsansız karo hiçbir kutuyla kesişmez (16 piksel pay) ve yalnızca etiketli görüntülerden alınır.

## Bölme (sızıntı önleme)

- **SARD:** Kareler ardışık videodur. Doğrulama, 892–1336 numaralı ardışık kare bloğudur.
- **HERIDAL:** Doğrulama, eğitimde hiç kullanılmayan konum kodlarından oluşur: BLA, BRS, CAP, RAK, SB.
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
- **Lisanslar:** HERIDAL ve SARD kendi lisanslarına tabidir. WiSARD ve Cyprus verileri eğitimde kullanılmadan önce lisans teyidi gerektirir.

---

## Test kümesi (`test-seti`)

Modelleri karşılaştırmak için kullanılan bağımsız küme. Görüntüler **gerçek** İHA görüntüleridir; yalnızca sis sentetik eklenmiştir. Eğitimde, doğrulamada ya da kalibrasyonda kullanılmadı. Boyutu (157 MB) nedeniyle repoda yoktur; klasör yapısı ve biçim aşağıda.

```
test-seti/
  goruntuler/   50 JPEG (hafif-N, orta-N, yogun-N, temiz-N, insansiz-N)
  etiketler/    50 YOLO etiketi (sınıf cx cy w h, 0-1 normalize; insansızlarda boş dosya)
  siniflar.txt  human
```

| Özellik | Değer |
|---|---|
| Görüntü / insan | 50 görüntü, 196 insan (40 insanlı, 10 insansız) |
| Kaynak | 36 HERIDAL (CC BY 3.0), 14 WiSARD (MIT) |
| Sis düzeyi (insanlı) | 10 temiz, 11 hafif, 11 orta, 8 yoğun; insansızlarda karışık düzeyler |
| Çözünürlük | Karışık (örn. 4000×3000 ×25, 2688×1512 ×7, 3840×2160 ×5) |
| Kutu yüksekliği | Medyan 54 px; yalnızca 2 kutu 32 px'in altında |

**Sınırlar:** Sis sentetiktir (Koschmieder), gerçek sis başarımını ölçmez. Ağaç altında ya da eğik açıyla çekilmiş WiSARD uçuşları alınmadı; küme bu yönüyle kolaylaştırılmıştır. Yalnızca 50 görüntü olduğundan güven aralıkları geniştir ([RESULTS.md](../../results/README.md)). WiSARD karelerinde seçilebilen yüzler bulanıklaştırıldı.

**Değişiklikler ve atıflar:** HERIDAL: sentetik sis, insansız kareler 2688×1512 kırpıldı. WiSARD: sentetik sis, yüz bulanıklaştırma, insan kutuları yeniden etiketlendi.
- D. Božić-Štulić, Ž. Marušić, S. Gotovac, "Deep Learning Approach in Aerial Imagery for Supporting Land Search and Rescue Missions", IJCV, 2019 (HERIDAL, CC BY 3.0).
- D. Broyles, C. Hayner, K. Leung, "WiSARD: A Labeled Visual and Thermal Image Dataset for Wilderness Search and Rescue", IROS, 2022 (MIT lisansı, telif: 2022 Daniel Broyles, Christopher Hayner, Karen Leung).
