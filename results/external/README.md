# Hazır modellerle karşılaştırma

> Nihai modelimiz AeroHumaze, havadan insan tespiti için yayımlanmış hazır modellerle aynı test görüntülerinde ve aynı değerlendiriciyle karşılaştırıldı. Test sisi, AeroHumaze eğitiminde kullanılandan farklı bir üretimle eklendi.

> [!IMPORTANT]
> **En yüksek mAP50 AeroHumaze modelinde: 0,571. En yakın hazır model 0,481.** Fark +0,090 [+0,011, +0,169], köşeli parantez %95 güven aralığı. Üstünlük hafif ve orta siste belirgin; yoğun siste AerialPerson-n öne geçiyor. Eğitimdekiyle aynı sis kullanıldığında fark +0,220 çıkıyordu, yani o farkın yarısından fazlası sis üretiminin tanıdık olmasından geliyordu.

---

## 1. Ne karşılaştırıldı

| Model | Mimari | Parametre | Eğitim verisi | Lisans |
|---|---|---|---|---|
| **AeroHumaze (bizim)** | YOLO26n | 2,53 M | SARD + HERIDAL'dan ayıklanmış, temiz + sentetik sisli karma set | Belirlenmedi |
| [AerialPerson-l](https://huggingface.co/alejp1998/AerialPerson-YOLO26) | YOLO26l | 26,18 M | HERIDAL, SARD, LADD, NOMAD | AGPL-3.0 |
| [AerialPerson-n](https://huggingface.co/alejp1998/AerialPerson-YOLO26) | YOLO26n | 2,50 M | HERIDAL, SARD, LADD, NOMAD | AGPL-3.0 |
| [yehort-n](https://huggingface.co/yehort/yolo11n-1280-sar-person-e3-real-plus-10pct-synth) | YOLO11n | 2,60 M | VisDrone, SeaDronesSee, yaklaşık %10 sentetik | Yalnızca araştırma |
| [cvit](https://github.com/AntonioDantas/cvit) | YOLO11x | 56,87 M | Sentetik: gerçek afet görüntülerine yerleştirilmiş insanlar | Belirtilmemiş |

**AeroHumaze**, YOLO26n mimarisinin bu proje için eğittiğimiz sürümüdür. Ad; *aero* (havadan), *human* (insan) ve *haze* (pus) kelimelerinden gelir. Mimari Ultralytics'e aittir. Görüntüler bize ait değil. Hazır veri setlerinden (HERIDAL, SARD) uygun kareleri ayıkladık, bir bölümüne sentetik sis ekledik ve temiz ile sisli karolardan oluşan karma bir eğitim seti hazırladık. Ayrıntı: [`scripts/data/README.md`](../../scripts/data/README.md).

```
Test        50 gerçek İHA görüntüsü, 196 insan, 10 insansız görüntü · HERIDAL + WiSARD · farklı üretilmiş sentetik sis
Ölçüm       Hepsi aynı kodla: 640 karo, adım 512, NMS IoU 0,3, eşleşme IoU 0,5, güven 0,25, mAP için 0,001
Ölçek       Her model 1,00, 0,75 ve 0,50 ölçekte ölçüldü
yehort-n    1280 girdiyle eğitilmiş; hem 640 hem 1280 girdiyle denendi
```

Neden üç ölçek: Hazır modeller farklı insan boyutlarıyla eğitilmiş olabilir. Yalnızca özgün boyutta ölçmek onlara haksızlık olurdu. Aşağıda aksi yazmadıkça her model **kendi en iyi ölçeğindedir**.

### Neden farklı sis

İlk test kümesinin sisi, AeroHumaze eğitim verisini üreten kodla ve aynı parametre aralığıyla eklenmişti. Bu, AeroHumaze modeline avantaj sağlıyordu. Aynı görüntülerin sissiz orijinallerine dönüp sisi baştan, başka bir üretimle ekledik:

| | Eğitim ve ilk test kümesi | Farklı sisli test kümesi |
|---|---|---|
| Sisin dağılımı | Kare ya da karo içinde sabit | Kare içinde değişken: eğim ve bölgesel yoğunluk |
| Ortalama geçirgenlik `t` | 0,30–0,80 | Hafif 0,60–0,75 · orta 0,42–0,58 · yoğun 0,22–0,36 |
| Hava ışığı `A` | 0,80–1,00, gri | 0,60–0,80, hafif mavimsi |
| Ayrıntı kaybı | Yok | Sisle artan bulanıklık |
| Kamera gürültüsü | Yok | Var |

Sahneler, etiketler ve 14 temiz görüntü iki kümede aynıdır. Ayarlar ve tohum, modeller yeni kümede çalıştırılmadan önce sabitlendi, sonuçlara bakılarak değiştirilmedi. Üretim: [`scripts/data/make_fog_variant.py`](../../scripts/data/make_fog_variant.py). Kümenin ayrıntısı: [`scripts/data/README.md`](../../scripts/data/README.md#farklı-sisli-test-kümesi).

---

## 2. Genel sonuç

![Genel mAP50](genel_map50.png)

| Model | Ölçek | mAP50 [%95 GA] | Recall | Precision | F1 | Yanlış alarm / görüntü | AeroHumaze farkı [%95 GA] |
|---|---|---|---|---|---|---|---|
| **AeroHumaze (bizim)** | 1,00 | **0,571** [0,462–0,683] | **0,612** | **0,612** | **0,612** | 1,52 |  |
| AerialPerson-l | 0,50 | 0,481 [0,394–0,581] | 0,485 | 0,590 | 0,532 | 1,32 | +0,090 [+0,011, +0,169] |
| AerialPerson-n | 0,50 | 0,433 [0,336–0,538] | 0,429 | 0,522 | 0,471 | 1,54 | +0,138 [+0,031, +0,258] |
| yehort-n (640) | 0,75 | 0,384 [0,246–0,529] | 0,362 | 0,612 | 0,455 | **0,90** | +0,187 [+0,100, +0,277] |
| yehort-n (1280) | 0,50 | 0,364 [0,255–0,493] | 0,413 | 0,583 | 0,484 | 1,16 | +0,207 [+0,122, +0,286] |
| cvit | 0,50 | 0,137 [0,076–0,213] | 0,158 | 0,242 | 0,191 | 1,94 | +0,435 [+0,336, +0,527] |

Fark aralıklarının hiçbiri 0'ı içermiyor, ama AerialPerson-l için alt sınır 0'a çok yakın. Aralıklar, aynı yeniden örneklenmiş görüntülerle, eşli bootstrap 2000 turla hesaplandı.

AerialPerson-l'nin parametresi bizimkinin yaklaşık 10 katı, cvit'inki 22 katı. Bu testte modelin büyüklüğü, göreve uygun eğitimin yerini tutmadı.

### Bulunan insan ve yanlış alarm

![Recall ve yanlış alarm](recall_yanlis_alarm.png)

AeroHumaze 196 insanın 120'sini, AerialPerson-l 95'ini buluyor. Karşılığında görüntü başına yanlış alarmı biraz daha yüksek: 1,52'ye karşı 1,32. AerialPerson-n ile yanlış alarm neredeyse aynı (1,54), bulunan insan 84.

yehort-n daha az yanlış alarm veriyor, ama insanların yarısından fazlasını kaçırıyor. Kurtarmada kaçırılan insan, yanlış alarmdan pahalıdır.

---

## 3. Sis düzeyine göre

![Sis düzeyine göre mAP50](sis_duzeyi_map50.png)

| Model | Temiz | Hafif sis | Orta sis | Yoğun sis | Sisli, toplam |
|---|---|---|---|---|---|
| **AeroHumaze (bizim)** | **0,679** | **0,653** | **0,541** | 0,494 | **0,547** |
| AerialPerson-l | 0,636 | 0,542 | 0,397 | 0,478 | 0,438 |
| AerialPerson-n | 0,619 | 0,478 | 0,288 | **0,546** | 0,377 |
| yehort-n (640) | 0,466 | 0,569 | 0,521 | 0,147 | 0,406 |
| yehort-n (1280) | 0,555 | 0,400 | 0,453 | 0,170 | 0,317 |
| cvit | 0,248 | 0,265 | 0,083 | 0,002 | 0,108 |

AeroHumaze farkı:

| Rakip | Temiz, 10 görüntü | Sisli, 30 görüntü |
|---|---|---|
| AerialPerson-l | +0,043 [−0,067, +0,127] | +0,108 [−0,001, +0,204] |
| AerialPerson-n | +0,060 [−0,085, +0,168] | +0,169 [+0,017, +0,319] |
| yehort-n (640) | +0,213 [+0,060, +0,368] | +0,141 [+0,035, +0,256] |
| yehort-n (1280) | +0,124 [+0,040, +0,175] | +0,230 [+0,112, +0,343] |
| cvit | +0,431 [+0,191, +0,564] | +0,439 [+0,323, +0,549] |

- AerialPerson-l ile ne temiz ne sisli alt kümede fark kesin; sisli aralık 0'a çok az taşıyor. Kesin olan, 50 görüntünün tamamındaki farktır.
- AerialPerson-n ile sisli görüntülerde fark kesin, temizde değil. Yoğun siste ise AerialPerson-n daha yüksek: 0,546'ya karşı 0,494. Bu düzeyde yalnızca 8 görüntü var.

Düzeyler farklı sahnelerden oluşur ve her birinde 8–11 görüntü vardır. Aynı düzeydeki modeller karşılaştırılmalıdır; bir modelin düzeyler arasındaki iniş çıkışı tek başına sisin etkisini göstermez.

---

## 4. Sis üretiminin etkisi

![Sis üretimi değişince mAP50](sis_degisimi.png)

Aynı 30 sisli görüntü, aynı ölçek; yalnızca eklenen sis farklı:

| Model | Eğitimdeki sis üretimi | Farklı sis üretimi | Değişim [%95 GA] |
|---|---|---|---|
| **AeroHumaze (bizim)** | 0,714 | 0,547 | −0,168 [−0,257, −0,086] |
| AerialPerson-l | 0,437 | 0,438 | +0,002 [−0,037, +0,052] |
| AerialPerson-n | 0,378 | 0,377 | −0,001 [−0,050, +0,062] |
| yehort-n (640) | 0,328 | 0,406 | +0,078 [+0,014, +0,138] |
| yehort-n (1280) | 0,392 | 0,317 | −0,076 [−0,159, −0,006] |
| cvit | 0,148 | 0,108 | −0,041 [−0,112, +0,016] |

AeroHumaze modelinin düşüşü en büyük ve kesin. AerialPerson modelleri neredeyse hiç değişmedi. AeroHumaze, eğitimde gördüğü sis türüne kısmen uyum sağlamış; bu üstünlüğün bir kısmı başka bir sise taşınmıyor. Yeni sisin yoğun düzeyi eskisinden biraz daha koyu olduğundan düşüşün bir bölümü zorluk artışından da gelebilir; ancak AerialPerson modellerinin düşmemesi, bunun tek açıklama olmadığını gösteriyor.

İlk kümedeki tam sonuçlar, kıyas için:

| Model | Ölçek | mAP50 | Recall | Yanlış alarm / görüntü | AeroHumaze farkı [%95 GA] |
|---|---|---|---|---|---|
| **AeroHumaze (bizim)** | 1,00 | 0,698 | 0,760 | 1,88 |  |
| AerialPerson-l | 0,50 | 0,478 | 0,520 | 1,88 | +0,220 [+0,136, +0,306] |
| AerialPerson-n | 0,50 | 0,434 | 0,454 | 1,70 | +0,264 [+0,161, +0,359] |
| yehort-n (640) | 0,75 | 0,319 | 0,286 | 0,82 | +0,379 [+0,276, +0,475] |
| yehort-n (1280) | 0,50 | 0,414 | 0,408 | 0,96 | +0,284 [+0,192, +0,370] |
| cvit | 0,50 | 0,164 | 0,204 | 2,18 | +0,534 [+0,438, +0,617] |

---

## 5. Ölçek denetimi

Farklı sisli kümede mAP50, üç ölçekte:

| Model | 1,00 | 0,75 | 0,50 |
|---|---|---|---|
| **AeroHumaze (bizim)** | **0,571** | 0,553 | 0,480 |
| AerialPerson-l | 0,226 | 0,414 | **0,481** |
| AerialPerson-n | 0,205 | 0,287 | **0,433** |
| yehort-n (640) | 0,273 | **0,384** | 0,331 |
| yehort-n (1280) | 0,109 | 0,221 | **0,364** |
| cvit | 0,044 | 0,064 | **0,137** |

Hazır modellerin hepsi küçültülmüş görüntüde daha iyi. AeroHumaze özgün boyutta en iyi; sistem de özgün boyutta çalışır. AeroHumaze 0,50 ölçekte 0,480'e iniyor, yani AerialPerson-l ile eşitleniyor.

---

## 6. Sınırlar

> [!WARNING]
> **Koşullar hâlâ kısmen AeroHumaze modelinin lehine.** Sis üretimi artık farklı, ama modelimiz sentetik sisle ve test görüntülerinin çoğunun kaynağı olan HERIDAL'la eğitildi. Model kartlarında hazır modellerin sisle eğitildiğine dair bir bilgi yok; yehort-n ve cvit HERIDAL'la da eğitilmemiş. Doğru ifade "her ortamda daha iyi" değil, "bu projenin koşullarında daha iyi" olur.

- **Gerçek sisli test kümesi yok.** Gerçek siste çekilmiş, insan içeren ve eğitim kaynaklarından tamamen bağımsız bir İHA görüntü kümesi aradık; taradığımız kaynaklarda uygun bir küme bulamadık ve kendimiz de oluşturamadık. Bunun yerine, modelimizin eğitiminde kullanılmamış gerçek görüntülere farklı yoğunluklarda sentetik sis ekleyip karma bir test kümesi hazırladık. Farklı sis üretimi testi daha zorlu ve daha gerçekçi yapar, ama gerçek sisin yerini tutmaz.
- Yeni sis tek bir üretim ve tek tohumdur. Başka bir sis türünde sıralama değişebilir.
- Test görüntüleri eğitimde yoktur, ama küme tamamen bağımsız değildir: çoğu, eğitimde de kullanılan HERIDAL veri setinin başka görüntüleridir.
- 50 görüntü azdır, güven aralıkları geniştir.
- Aynı sahnelerin ilk hali, kendi dört modelimiz arasından seçim yaparken de kullanıldı. Bizim sonucumuz bu yüzden biraz iyimser olabilir.
- En iyi ölçek test sonucuna bakılarak seçildi. Bu, hazır modellerin lehinedir.
- Güven eşiği her modelde 0,25'tir, modele göre ayarlanmadı. mAP50 bu seçimden etkilenmez; recall, precision, F1 ve yanlış alarm etkilenir.
- AerialPerson da HERIDAL ile eğitildi. Test görüntülerimizi eğitimde görüp görmediği bilinmiyor; gördüyse sonucu olduğundan iyi çıkmıştır.
- İlk kümede AeroHumaze modelinin yanlış alarmı burada 1,88, [`results/README.md`](../README.md) içinde 1,86. Aradaki fark, 50 görüntüde tek bir fazla kutudur.

---

## Dosyalar

```
kareler/farkli_sis/   Kare başına skorlar ve eşleşmeler, ana sonuç
kareler/ayni_sis/     Eğitimdeki sis üretimiyle, kıyas için
olcumler.json         Özet sayılar ve güven aralıkları
*.png                 Grafikler
```

Betikler [`scripts/evaluation/`](../../scripts/README.md#evaluation) altındadır: `external_models.py` ölçer, GPU önerilir; `external_charts.py` özet sayıları ve grafikleri üretir.

Yeniden üretme, proje kökünden. `foggy-test-dataset` [release sayfasından](https://github.com/berkevnl/adaptive-uav-sar-detection/releases/tag/dataset-v1.0) indirilir:

```bash
python scripts/evaluation/external_models.py --data <foggy-test-dataset> --fog farkli_sis --weights <hazır ağırlık klasörü>
python scripts/evaluation/external_models.py --data <test-seti> --fog ayni_sis --weights <hazır ağırlık klasörü>
python scripts/evaluation/external_charts.py
```

Hazır modellerin ağırlıkları kendi lisanslarına tabidir ve repoya girmez; yukarıdaki bağlantılardan indirilir. `external_models.py` içindeki dosya adlarıyla kaydedilmelidir.
