# Veri

> Eğitim ve doğrulama için `yeni_dataset`, model karşılaştırması için ayrı bir test kümesi. Veri setleri repoda yoktur, yalnızca farklı sisli test kümesi release olarak yayımlandı; kaynaklar, bölme kuralları ve lisanslar aşağıda.

```
yeni_dataset    2750 eğitim + 550 doğrulama karosu · SARD + HERIDAL · temiz + sentetik sis
test-seti       50 gerçek İHA görüntüsü · HERIDAL + WiSARD · sentetik sis · eğitimde hiç kullanılmadı
```

Tek sınıf (`human`), YOLO biçimi. Karo bilgileri: [`manifest.csv`](manifest.csv) · Örnek tabaka: [`ornek_sis.jpg`](ornek_sis.jpg)

---

## Eğitim ve doğrulama verisi

| Bölme | Karo | SARD | HERIDAL | İnsansız karo | Kutu |
|---|---|---|---|---|---|
| train | 2.750 | 1.500 | 1.250 | 275 | 4.280 |
| val | 550 | 300 | 250 | 55 | 673 |

Koşullar: Her karo tek bir koşulda kullanılır.

| Koşul | Anlamı | Train | Val |
|---|---|---|---|
| `temiz` | Sis eklenmemiş | 1.210 | 242 |
| `sis_ham` | Sentetik sis, iyileştirilmemiş | 770 | 154 |
| `sis_iyi` | Sentetik sis + Fast DCP | 770 | 154 |

`ornek_sis.jpg`: doğrulama karoları, üstte HERIDAL altta SARD; sütunlar temiz, hafif, orta, yoğun sis. Kutular ve etiket modelin çıktısıdır, `make_sample_sheet.py` üretir.

Sis karolamadan sonra uygulanır: `I = J·t + A·(1−t)`, `t = 0,3–0,8`, `A = 0,8–1,0`. Her karonun `t` ve `A` değeri `manifest.csv` içindedir.

### Karolama ve bölme

| | Kural |
|---|---|
| Karolama | HERIDAL 4000×3000'den 3000×2250'ye küçültülür; SARD 1920×1080. Karolar 640×640 |
| İnsanlı karo | Bir kişiyi tam içerir; diğer kutuların en az %60'ı içeride ya da tamamen dışarıdadır |
| İnsansız karo | Hiçbir kutuyla kesişmez 16 piksel payla; yalnızca etiketli görüntülerden |
| SARD bölmesi | Kareler ardışık videodur: doğrulama, 892–1336 numaralı ardışık blok |
| HERIDAL bölmesi | Doğrulama, eğitimde hiç kullanılmayan konum kodları: BLA, BRS, CAP, RAK, SB |
| Sızıntı denetimi | Eğitim ve doğrulama arasında içerik benzerliği, en yüksek SARD 0,824 ve HERIDAL 0,561; sınır 0,95 |

> [!NOTE]
> **Adlandırma:** `<kaynak>_<bölme>_<koşul>_<tür>_<sıra>`, örnek `heridal_val_sis-iyi_insanli_0042`. Orijinal dosya adı, karo konumu ve sis parametreleri `manifest.csv` içindedir.

Sınırlılıklar: SARD ardışık video olduğundan aynı bölmede çok benzer karolar vardır. Etiketler örneklemeyle kontrol edildi, tek tek incelenmedi. Bazı kişiler ağır örtülüdür. HERIDAL'da etiketsiz 561 eğitim görüntüsü ve eğitim görüntülerinin birebir kopyası olan 65 test görüntüsü dışlandı.

---

## Test kümesi

Modelleri karşılaştırmak için kullanılan ayrı küme. Görüntüler gerçek İHA görüntüleridir, yalnızca sis sentetik eklenmiştir. Eğitimde ve doğrulamada kullanılmadı. 157 MB olduğu için repoda yoktur.

```
test-seti/
  goruntuler/   50 JPEG: temiz, hafif, orta, yogun, insansiz
  etiketler/    50 YOLO etiketi, insansız görüntüde boş dosya
  siniflar.txt  human
```

| Özellik | Değer |
|---|---|
| Görüntü / insan | 196 insan, 40 insanlı ve 10 insansız görüntü |
| Kaynak | 36 HERIDAL, 14 WiSARD |
| Sis düzeyi, insanlı | 10 temiz, 11 hafif, 11 orta, 8 yoğun; insansızlarda karışık düzeyler |
| Çözünürlük | Karışık, çoğu 4000×3000 |
| Kutu yüksekliği | Medyan 54 px; yalnızca 2 kutu 32 px'in altında |

> [!WARNING]
> **Sınırlar:** Gerçek siste çekilmiş, insan içeren ve tamamen bağımsız bir küme bulamadık ve oluşturamadık; bu yüzden sis sentetiktir ve sonuçlar gerçek sis başarımını ölçmez. Görüntülerin çoğu, eğitimde de kullanılan HERIDAL'ın başka görüntüleridir. Ağaç altında ya da eğik açıyla çekilmiş WiSARD uçuşları alınmadı, küme bu yönüyle kolaylaştırılmıştır. 50 görüntü az olduğundan güven aralıkları geniştir.

Sis, eğitim verisini üreten `add_haze` ile ve aynı parametre aralığıyla eklendi.

Değişiklikler: HERIDAL: sentetik sis, insansız kareler 2688×1512 kırpıldı. WiSARD: sentetik sis, seçilebilen yüzler bulanıklaştırıldı, insan kutuları yeniden etiketlendi.

### Farklı sisli test kümesi

`foggy-test-dataset`, [release sayfasından](https://github.com/berkevnl/adaptive-uav-sar-detection/releases/tag/dataset-v1.0) indirilir (686 MB). Hazır modellerle karşılaştırmada kullanılır. Aynı 50 görüntü ve aynı etiketler; 36 sisli görüntünün sisi, sissiz orijinalinden başlanarak `add_varied_haze` ile yeniden eklendi. 14 temiz görüntü değişmedi.

```
foggy-test-dataset/
  images/       50 JPEG: clear, light, medium, dense, empty
  labels/       50 YOLO etiketi, insansız görüntüde boş dosya
  clean/        36 PNG, sisli görüntülerin sissiz halleri
  classes.txt   human
  fog.csv       Sis düzeyi ve parametreleri
  sources.csv   Kaynak veri seti ve orijinal dosya adı
  LICENSES.md   Lisanslar, atıflar, değişiklikler
```

| | Eğitim ve `test-seti` | `foggy-test-dataset` |
|---|---|---|
| Geçirgenlik `t` | Sabit, 0,30–0,80 | Kare içinde değişken; ortalaması hafif 0,60–0,75, orta 0,42–0,58, yoğun 0,22–0,36 |
| Hava ışığı `A` | 0,80–1,00, gri | 0,60–0,80, hafif mavimsi |
| Bulanıklık ve gürültü | Yok | Var |

```bash
python scripts/data/make_fog_variant.py --test <test-seti> --clean <foggy-test-dataset/clean> --out <yeni klasör>
```

Ayarlar ve tohum, modeller bu kümede çalıştırılmadan önce sabitlendi. Sonuçlar: [`results/external/README.md`](../../results/external/README.md).

---

## Kaynaklar ve lisanslar

| Veri | Lisans | Atıf |
|---|---|---|
| HERIDAL | CC BY 3.0 | D. Božić-Štulić, Ž. Marušić, S. Gotovac, *Deep Learning Approach in Aerial Imagery for Supporting Land Search and Rescue Missions*, IJCV, 2019 |
| SARD | CC BY 4.0 ([IEEE DataPort](https://ieee-dataport.org/documents/search-and-rescue-image-dataset-person-detection-sard)) | S. Sambolek, M. Ivašić-Kos, *Search and Rescue Image Dataset for Person Detection - SARD*, IEEE DataPort, doi:10.21227/ahxm-k331 |
| WiSARD | MIT, © 2022 Daniel Broyles, Christopher Hayner, Karen Leung | D. Broyles, C. Hayner, K. Leung, *WiSARD: A Labeled Visual and Thermal Image Dataset for Wilderness Search and Rescue*, IROS, 2022 |

Veri setlerinin lisansları projeden bağımsızdır; kullanmadan önce kaynağındaki koşullara bakın.
