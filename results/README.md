# Model karşılaştırması ve nihai model

> Dört modeli aynı veri, aynı bölme ve aynı değerlendiriciyle eğittik ve ölçtük. Nihai model, doğrulama ve test sonuçlarına birlikte bakılarak seçildi.

> [!IMPORTANT]
> **Nihai model: YOLO26n, projedeki adıyla AeroHumaze.** Dört model istatistiksel olarak birbirine yakın çıktı; hiçbiri "kesin kazanan" değil. YOLO26n, doğrulama ile test arasında en tutarlı, recall'u yüksek ve sisli testte en iyi model olduğu için seçildi. Gerekçe ve sınırlar [Bölüm 4](#4-seçim) ve [Bölüm 5](#5-nihai-model)'te.

Yayımlanmış hazır modellerle karşılaştırma ayrı dokümanda: [`external/README.md`](external/README.md). Orada test sisi farklı bir üretimle eklendi.

---

## 1. Ne karşılaştırıldı

| Model | Kaynak | Parametre | Not |
|---|---|---|---|
| **YOLO26n** | Ultralytics | 2,53 M | Ultralytics’in uç cihazlara yönelik sürümü |
| YOLOv11n | Ultralytics | 2,60 M | |
| YOLOv8n | Ultralytics | 3,14 M | |
| YOLOX-s-lite | TI `edgeai-yolox` | 8,94 M | TI'nin uç donanım sürümü, ReLU; farklı eğitim tarifi |

```
Veri        yeni_dataset: 2750 eğitim / 550 doğrulama karosu, SARD + HERIDAL, temiz + sentetik sis
Ayar        640 px · 100 epoch · patience 20 · batch 16 · tohum 42 · mosaic 1,0, son 10 epoch kapalı
YOLOX       Aynı veri ve bölme; SGD, EMA, kosinüs öğrenme oranı, patience yok
Ölçüm       Hepsi aynı kodla: 640 karo, adım 512, NMS IoU 0,3, güven 0,25, mAP için 0,001
```

İki ölçüm kümesi:

| Küme | İçerik | Neyi ölçer |
|---|---|---|
| **Doğrulama** | 550 karo, eğitimle aynı dağılım, sahne bazında ayrılmış | Dağılım içi başarım |
| **Test** | 50 gerçek İHA görüntüsü, tam çözünürlük, hafif / orta / yoğun sentetik sis, HERIDAL + WiSARD, eğitimde yok | Görülmemiş sahnede genelleme |

Test kümesinin ayrıntısı: [`scripts/data/README.md`](../scripts/data/README.md#test-kümesi).

---

## 2. Doğrulama sonuçları

| Model | mAP50 [%95 GA] | Recall | Precision | F1 | Yanlış alarm / karo |
|---|---|---|---|---|---|
| **YOLOv8n** | **0,779** [0,747–0,810] | 0,741 | **0,780** | **0,760** | **0,26** |
| YOLOX-s-lite | 0,756 [0,722–0,790] | **0,759** | 0,671 | 0,713 | 0,45 |
| YOLOv11n | 0,755 [0,722–0,786] | 0,747 | 0,693 | 0,719 | 0,41 |
| YOLO26n | 0,753 [0,718–0,787] | **0,759** | 0,701 | 0,729 | 0,40 |

Doğrulamada YOLOv8n önde özellikle precision ve yanlış alarmda. Güven aralıkları örtüşüyor, fark kesin değil.

## 3. Test sonuçları, 50 gerçek görüntü

| Model | mAP50 [%95 GA] | Recall | Precision | F1 | Yanlış alarm / görüntü |
|---|---|---|---|---|---|
| **YOLO26n** | **0,698** [0,622–0,776] | 0,760 | **0,616** | **0,680** | 1,86 |
| YOLOX-s-lite | 0,682 [0,598–0,766] | 0,735 | 0,543 | 0,625 | 2,42 |
| YOLOv8n | 0,668 [0,590–0,750] | 0,694 | 0,607 | 0,648 | **1,76** |
| YOLOv11n | 0,628 [0,548–0,716] | **0,776** | 0,494 | 0,603 | 3,12 |

Sis düzeyine göre mAP50:

| Alt küme | Görüntü | YOLO26n | YOLOv8n | YOLOv11n | YOLOX-s-lite |
|---|---|---|---|---|---|
| Temiz | 10 | 0,680 | 0,712 | 0,682 | **0,778** |
| Hafif sis | 11 | **0,756** | 0,686 | 0,635 | 0,713 |
| Orta sis | 11 | **0,625** | 0,612 | 0,598 | 0,566 |
| Yoğun sis | 8 | **0,804** | 0,681 | 0,635 | 0,728 |

İnsansız 10 görüntüde yanlış alarm, görüntü başına: YOLO26n 0,40, YOLOv8n 0,60, YOLOX 1,00, YOLOv11n 1,30.

Testte YOLO26n önde, özellikle sisli görüntülerde. Bu kümede yalnızca 50 görüntü var; aralıklar geniş.

---

## 4. Seçim

Ölçüt: Her kümede mAP50, recall ve F1'in ortalaması alındı, sonra iki küme eşit ağırlıkla ortalandı. Aralıklar, aynı yeniden örneklenmiş görüntülerle, eşli bootstrap 2000 turla hesaplandı.

| Model | Bileşik skor [%95 GA] | Lidere göre fark (%95 GA) |
|---|---|---|
| **YOLO26n** | **0,730** [0,692–0,762] | lider |
| YOLOv8n | 0,715 [0,675–0,749] | −0,018 … +0,051 |
| YOLOX-s-lite | 0,712 [0,670–0,747] | −0,014 … +0,051 |
| YOLOv11n | 0,705 [0,670–0,737] | −0,005 … +0,054 |

Fark aralıklarının hepsi 0'ı içeriyor: dört model istatistiksel olarak ayırt edilemiyor. Bu yüzden eşitlik bozucu sıra uygulandı:

1. Doğrulama ile test skoru arasındaki fark küçük olan, yani daha tutarlı. Fark 0,01'den küçükse eşit sayılır.
2. Eşitse çıkarım süresi daha düşük olan.

| Model | Doğrulama–test farkı | Çıkarım, ms |
|---|---|---|
| **YOLO26n** | **0,034** | 9,95 |
| YOLOX-s-lite | 0,062 | 17,76 |
| YOLOv11n | 0,072 | 9,19 |
| YOLOv8n | 0,090 | **6,69** |

Çıkarım süresi: RTX 5060 Laptop GPU, tek 640×640 karo, ön işlem ve NMS dahil. YOLO26n en tutarlı model olduğu için seçildi.

> [!WARNING]
> **Seçim kuralı sonradan yazıldı.** Eşitlik bozucu sıra, üç Ultralytics modelinin sonuçları görüldükten sonra, YOLOX sonuçlarından önce belirlendi. Sonuçlardan tamamen bağımsız değildir. Ayrıca doğrulama ve test için eşit ağırlık benim seçimimdi.

Ağırlığa duyarlılık: doğrulama ağırlığı arttıkça bileşik skor sırası:

| Doğrulama ağırlığı | Sıra |
|---|---|
| %30 | YOLO26n › YOLOX › YOLOv8n › YOLOv11n |
| **%50, seçilen** | **YOLO26n** › YOLOv8n › YOLOX › YOLOv11n |
| %70 | YOLO26n 0,737 › YOLOv8n 0,733 › … |
| %90 | **YOLOv8n** › YOLO26n › … |

Yalnızca doğrulamaya neredeyse tam güvenirsek YOLOv8n öne geçer.

---

## 5. Nihai model

YOLO26n seçildi. Eğittiğimiz bu ağırlık, hazır modellerle karşılaştırmada ve ana README'de **AeroHumaze** adıyla anılır (*aero* + *human* + *haze*). Mimari Ultralytics'e aittir. Bu dokümanda mimariler karşılaştırıldığı için YOLO26n adı korundu.

Seçim gerekçesi:

- Genelleme: Doğrulamadan teste en az düşen model (0,747 → 0,713). YOLOv8n 0,760 → 0,670.
- Recall: Kurtarmada kaçırılan insan, yanlış alarmdan pahalıdır. YOLO26n recall'da doğrulamada 0,759 ve testte 0,760 ile üst sıralarda.
- Sisli test: Yoğun sislide mAP50 0,804, ikinci en iyi 0,728. İnsansız görüntülerde en az yanlış alarm.

Sınırlar:

- Fark istatistiksel olarak anlamlı değil. "En iyi model" değil, "makul ve savunulabilir seçim" denmeli.
- YOLOv8n doğrulamada daha iyi, precision ve yanlış alarmda, ve daha hızlı: 6,7 ms. Testin küçüklüğü bunu tersine çeviremez.
- Tek eğitim, tek tohum. 50 görüntülük test kümesinde sis sentetik; gerçek sisteki başarımı ölçmez.
- Test sisi eğitimdekiyle aynı kodla üretildi, bu yüzden bu bölümdeki test sayıları iyimserdir. Seçilen model farklı üretilmiş siste 0,571 mAP50 aldı. Diğer üç model o kümede ölçülmedi, seçim yenilenmedi.

### Sis giderme ve güven eşiği

Karar: standart çalışma ham görüntü üzerindedir. Sis giderme kapalı kalır; gelişmeyi güven eşiğinde aradık.

Sis giderme testte ham modeli geçemedi. Sisli 36 test görüntüsünde mAP50:

| Yöntem | mAP50 | Hamdan fark, eşli bootstrap %95 |
|---|---|---|
| Ham | 0,713 | |
| Sabit Fast DCP, omega 0,85 | 0,644 | −0,069 [−0,106, −0,029] |
| Sis düzeyine göre ayarlanan DCP | 0,689 | −0,024 [−0,062, +0,017] |

Tam rapor: [`comparison/adaptive_dcp.md`](comparison/adaptive_dcp.md). Ham model, eğitimdekiyle aynı üretilen sentetik sisten pek etkilenmiyor: test mAP50 temiz 0,680, hafif 0,756, orta 0,625, yoğun 0,804. Bu kümede zayıf nokta sis değil, precision. Farklı üretilmiş siste durum değişiyor: aynı görüntülerde test mAP50'si 0,698'den 0,571'e düştü, bkz. [`external/README.md`](external/README.md#4-sis-üretiminin-etkisi).

Sis gidermenin sınırları:

- Sis sentetiktir. Gerçek sisli görüntüde giderme farklı davranabilir, denenmedi.
- Test 36 sisli görüntüden oluşur. Ayarlanan DCP'nin −0,024 farkının aralığı 0'ı kapsıyor, yani ham ile eşit de olabilir.
- Omega eşlemesi doğrulamada 41–83 karoluk gruplarla seçildi. Orta sisteki +0,05 kazanç testte tekrarlanmadı.
- Test görüntüleri tam çözünürlüktür, eğitim karoları küçültülmüş HERIDAL karolarıdır. DCP penceresi bu ölçek farkından etkilenmiş olabilir.
- Karoları çıkarımda 672 piksele gri dolguyla taşımak da kazandırmadı: doğrulamada +0,001, testte −0,010.

Çalışma noktası: güven eşiği YOLO26n için doğrulamada tarandı. F1 0,40–0,45 aralığında tepe yapıyor, test aynı yönü gösteriyor.

| Eşik | Test recall | Test precision | Test F1 | Yanlış alarm/görüntü |
|---|---|---|---|---|
| 0,25 | 0,760 | 0,616 | 0,680 | 1,86 |
| 0,40 | 0,709 | 0,688 | 0,698 | 1,26 |
| 0,45 | 0,689 | 0,714 | 0,701 | 1,08 |

Tam tablo: [`comparison/esik_yolo26n.md`](comparison/esik_yolo26n.md). Eşiği yükseltmek yanlış alarmı eşik 0,40'ta %32, 0,45'te %42 azaltır, recall'u 0,76'dan 0,69–0,71'e indirir. Bu bir takastır, bedava kazanç değil:

- Kurtarma modu, `--conf 0.25` varsayılan: kaçan insanı en aza indirir.
- Dengeli mod, `--conf 0.40`: yanlış alarm azalır, F1 biraz yükselir.

F1 farkı küçüktür ve 50 görüntülük testte güven aralığı hesaplanmadı. Eşik aralığı doğrulama F1 tepesinden belirlendi, test tablosu sonradan aynı yönde okundu.

Yeniden üretme: `python scripts/evaluation/compare_models.py threshold --dir results/comparison --name yolo26n --out results/comparison/esik_yolo26n.md`

### Boyuta göre recall

Model küçük insanlarda daha çok kaçırıyor. Eşik 0,25, kutunun uzun kenarı piksel:

| Küme | 16–32 px | 32–64 px | 64 px üstü |
|---|---|---|---|
| Doğrulama | 44/73 = 0,60 | 275/369 = 0,75 | 192/230 = 0,83 |
| Test | yok | 65/92 = 0,71 | 84/104 = 0,81 |

Tam tablo: [`comparison/boyut_recall.md`](comparison/boyut_recall.md). Önemli sınırlama: testte 32 pikselden küçük insan yok, doğrulamada da toplam 673 insanın yalnızca 73'ü bu boyutta. Küçük nesnelere yönelik bir mimari değişiklik bu veriyle testte ölçülemez; kazanç yalnızca doğrulamada görülebilir. Eşik 0,40'a çıkınca 16–32 px recall'u 0,60'tan 0,48'e düşer, yani yüksek eşik en çok küçük insanları kaçırtır.

Yeniden üretme: `python scripts/evaluation/size_recall.py --weights results/training/yolo26n/weights/yolo26n_final.pt --val <yeni_dataset> --test <test-seti> --out results/comparison/boyut_recall.md`

### Küçültülmüş ek geçiş

Fikir: model küçük görünen insanlarla eğitildiği için yakın, büyük görünen insanı kaçırabilir. Kareyi 0,75 ya da 0,5 kat küçültüp ikinci kez taramak büyük insanı eğitim ölçeğine yaklaştırabilir. Karolar 640 piksele gri dolguyla tamamlandı, böylece model onları yeniden büyütmedi.

| Varyant | Doğrulama mAP50 | Fark [%95] | Test mAP50 | Fark [%95] |
|---|---|---|---|---|
| Temel | 0,753 | | 0,698 | |
| Temel + 0,75 geçişi | 0,722 | −0,030 [−0,046, −0,014] | 0,699 | +0,002 [−0,030, +0,032] |
| Temel + 0,50 geçişi | 0,699 | −0,054 [−0,071, −0,032] | 0,725 | +0,028 [−0,009, +0,068] |
| Temel + 0,75, yalnızca büyük kutular | 0,728 | −0,025 [−0,036, −0,013] | 0,706 | +0,008 [−0,013, +0,033] |

Büyük insanlarda (128 px üstü) recall doğrulamada 12/17'den 14/17'ye çıktı, yani iki insan daha bulundu. Karşılığında yanlış alarm arttı ve doğrulama mAP50'si anlamlı biçimde düştü. Testte fark sıfırı kapsıyor ve testte 128 px üstü insan yok. Karar: eklenmedi. Büyük insan sayısı çok az olduğu için kazanç ölçülemiyor; yalnızca küçültülmüş geçiş ise tek başına çok daha kötü.

Tam tablo: [`comparison/olcek_gecis.md`](comparison/olcek_gecis.md). Yeniden üretme: `python scripts/evaluation/scale_pass.py --weights results/training/yolo26n/weights/yolo26n_final.pt --val <yeni_dataset> --test <test-seti> --out results/comparison/olcek_gecis.md`

### Mimari deneyi: P2 başlığı

Hata analizi küçük insanlarda düşük recall gösterdiği için YOLO26n'e 160×160 haritada ek bir P2 tespit başlığı eklendi. Aynı veri, aynı ayarlar, tek tohum.

| Ölçüt | YOLO26n | YOLO26n-P2 |
|---|---|---|
| Doğrulama mAP50 | 0,753 | 0,752 |
| Doğrulama 16–32 px recall | 0,60 | 0,55 |
| Test mAP50 | 0,698 | 0,683 |
| Gecikme, ms/karo | 1,58 | 2,28 |

P2 küçük insanlarda kazandırmadı, gecikmeyi yaklaşık %45 artırdı. Kabul edilmedi, nihai model değişmedi. Ayrıntı: [`comparison/mimari_p2.md`](comparison/mimari_p2.md).

İkinci deneme NWD kutu kaybı: mimari aynı, kutu kaybına Gauss mesafesi terimi eklendi.

| Ölçüt | YOLO26n | YOLO26n + NWD |
|---|---|---|
| Doğrulama mAP50 | 0,753 | 0,731 |
| Doğrulama 16–32 px recall | 0,60 | 0,52 |
| Test mAP50 | 0,698 | 0,720 |

Küçük insanlarda recall düştü, doğrulama mAP50'si düştü. Testteki artışın güven aralığı sıfırı kapsıyor. Kabul edilmedi. Ayrıntı: [`comparison/mimari_nwd.md`](comparison/mimari_nwd.md). Tek tohum olduğu için küçük farklar gürültü olabilir; ancak recall'daki yön de olumsuz olduğundan ek tohum denenmedi.

---

## 6. Eğitim çıktıları

Eğitim sırasında Ultralytics'in kendi `val` çıktısı 672×672 dolgulu girdi, en iyi epoch. Bölüm 2'deki sayılardan farklıdır, [Yöntem notları](#7-yöntem-notları)'na bakın.

| Model | En iyi epoch | mAP50 | mAP50-95 | Precision | Recall |
|---|---|---|---|---|---|
| YOLO26n | 56 / 76 | 0,779 | 0,467 | 0,780 | 0,698 |
| YOLOv11n | 50 / 70 | 0,784 | 0,446 | 0,792 | 0,698 |
| YOLOv8n | 79 / 99 | 0,802 | 0,472 | 0,821 | 0,737 |
| YOLOX-s-lite | 49 / 100 | 0,768 AP50, COCO | 0,458 | | |

YOLOX'un sayıları kendi COCO değerlendiricisindendir; diğerleriyle doğrudan karşılaştırılmaz. Karşılaştırma için Bölüm 2–3'teki ortak değerlendirici kullanıldı.

---

## 7. Yöntem notları

- Neden ortak değerlendirici: Ultralytics `val` ve YOLOX'un COCO değerlendirmesi AP'yi biraz farklı hesaplar. Hepsi aynı kodla ölçüldü: `scripts/evaluation/compare_models.py`.
- 672 girdi bulgusu: Ultralytics `val`, 640×640 karoyu 672×672'ye gri dolguyla taşır. Aynı model 640 düz girdide 0,706, 672'de 0,742 veriyor E0 modeliyle ölçüldü. Bu yüzden eğitim çıktısı sayıları (Bölüm 6) ortak değerlendiricinin sayılarından (Bölüm 2) yüksek çıkar. Sistem gerçekte 640 düz girdiyle çalışır.
- YOLOX eşit koşulda değil: Parametresi 3,5 kat fazla, eğitim tarifi farklı: SGD, EMA, patience yok. Adil bir mimari karşılaştırması değil, hazır tarifleriyle bir karşılaştırmadır.
- Güven aralıkları görüntüler yeniden örneklenerek hesaplandı; eğitim tekrarının varyansını içermez.

---

## Klasörler

```
comparison/    Ortak değerlendirici çıktıları: val_<model>.json, test_<model>.json,
               latency_<model>.json, rapor.md, secim.md
external/      Yayımlanmış hazır modellerle karşılaştırma
training/      Model başına eğitim çıktısı: metrics.csv, README.md, egitim/
```

Yeniden üretme: [`scripts/README.md`](../scripts/README.md) içinde `compare_models.py`. Ağırlıklar repoya girmez, yalnızca nihai model [`results/training/yolo26n/weights/`](training/yolo26n/weights/) altındadır. Eski deneyler, E0–E5: [`archive/`](../archive/experiments/README.md).
