# Model karşılaştırması ve nihai model

> Dört modeli **aynı veri, aynı bölme ve aynı değerlendiriciyle** eğittik ve ölçtük. Nihai model, doğrulama ve test sonuçlarına **birlikte** bakılarak seçildi.

> [!IMPORTANT]
> **Nihai model: YOLO26n.** Dört model istatistiksel olarak birbirine yakın çıktı; hiçbiri "kesin kazanan" değil. YOLO26n, doğrulama ile test arasında en tutarlı, recall'u yüksek ve sisli testte en iyi model olduğu için seçildi. Gerekçe ve sınırlar [Bölüm 4](#4-seçim) ve [Bölüm 5](#5-nihai-model)'te.

---

## 1. Ne karşılaştırıldı

| Model | Kaynak | Parametre | Not |
|---|---|---|---|
| **YOLO26n** | Ultralytics | 2,53 M | Ultralytics’in uç cihazlara yönelik sürümü |
| YOLOv11n | Ultralytics | 2,60 M | |
| YOLOv8n | Ultralytics | 3,14 M | |
| YOLOX-s-lite | TI `edgeai-yolox` | 8,94 M | TI'nin uç donanım sürümü (ReLU); farklı eğitim tarifi |

```
Veri        yeni_dataset: 2750 eğitim / 550 doğrulama karosu (SARD + HERIDAL, temiz + sentetik sis)
Ayar        640 px · 100 epoch · patience 20 · batch 16 · tohum 42 · mosaic 1,0 (son 10 epoch kapalı)
YOLOX       Aynı veri ve bölme; SGD, EMA, kosinüs öğrenme oranı (kendi tarifi), patience yok
Ölçüm       Hepsi aynı kodla: 640 karo, adım 512, NMS IoU 0,3, güven 0,25 (mAP için 0,001)
```

**İki ölçüm kümesi:**

| Küme | İçerik | Neyi ölçer |
|---|---|---|
| **Doğrulama** | 550 karo (eğitimdekiyle aynı dağılım, sahne bazında ayrılmış) | Dağılım içi başarım |
| **Test** | 50 gerçek İHA görüntüsü, tam çözünürlük, hafif / orta / yoğun sentetik sis (HERIDAL + WiSARD, eğitimde yok) | Görülmemiş sahnede genelleme |

Test kümesinin ayrıntısı: [`scripts/data/README.md`](../scripts/data/README.md#test-kümesi-test-seti).

---

## 2. Doğrulama sonuçları

| Model | mAP50 [%95 GA] | Recall | Precision | F1 | Yanlış alarm / karo |
|---|---|---|---|---|---|
| **YOLOv8n** | **0,779** [0,747–0,810] | 0,741 | **0,780** | **0,760** | **0,26** |
| YOLOX-s-lite | 0,756 [0,722–0,790] | **0,759** | 0,671 | 0,713 | 0,45 |
| YOLOv11n | 0,755 [0,722–0,786] | 0,747 | 0,693 | 0,719 | 0,41 |
| YOLO26n | 0,753 [0,718–0,787] | **0,759** | 0,701 | 0,729 | 0,40 |

Doğrulamada **YOLOv8n** önde (özellikle precision ve yanlış alarmda). Güven aralıkları örtüşüyor, fark kesin değil.

## 3. Test sonuçları (50 gerçek görüntü)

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

İnsansız 10 görüntüde yanlış alarm (görüntü başına): **YOLO26n 0,40**, YOLOv8n 0,60, YOLOX 1,00, YOLOv11n 1,30.

Testte **YOLO26n** önde, özellikle sisli görüntülerde. Bu kümede yalnızca 50 görüntü var; aralıklar geniş.

---

## 4. Seçim

**Ölçüt:** Her kümede mAP50, recall ve F1'in ortalaması alındı, sonra iki küme **eşit ağırlıkla** ortalandı. Aralıklar, aynı yeniden örneklenmiş görüntülerle (eşli bootstrap, 2000 tur) hesaplandı.

| Model | Bileşik skor [%95 GA] | Lidere göre fark (%95 GA) |
|---|---|---|
| **YOLO26n** | **0,730** [0,692–0,762] | lider |
| YOLOv8n | 0,715 [0,675–0,749] | −0,018 … +0,051 |
| YOLOX-s-lite | 0,712 [0,670–0,747] | −0,014 … +0,051 |
| YOLOv11n | 0,705 [0,670–0,737] | −0,005 … +0,054 |

Fark aralıklarının hepsi 0'ı içeriyor: **dört model istatistiksel olarak ayırt edilemiyor.** Bu yüzden eşitlik bozucu sıra uygulandı:

1. Doğrulama ile test skoru arasındaki fark küçük olan (daha tutarlı). Fark 0,01'den küçükse eşit sayılır.
2. Eşitse çıkarım süresi daha düşük olan.

| Model | Doğrulama–test farkı | Çıkarım (ms, medyan) |
|---|---|---|
| **YOLO26n** | **0,034** | 9,95 |
| YOLOX-s-lite | 0,062 | 17,76 |
| YOLOv11n | 0,072 | 9,19 |
| YOLOv8n | 0,090 | **6,69** |

Çıkarım süresi: RTX 5060 Laptop GPU, tek 640×640 karo, ön işlem ve NMS dahil. **YOLO26n en tutarlı model** olduğu için seçildi.

> [!WARNING]
> **Seçim kuralı sonradan yazıldı.** Eşitlik bozucu sıra, üç Ultralytics modelinin sonuçları görüldükten sonra, YOLOX sonuçlarından önce belirlendi. Sonuçlardan tamamen bağımsız değildir. Ayrıca doğrulama ve test için eşit ağırlık benim seçimimdi.

**Ağırlığa duyarlılık** (doğrulama ağırlığı arttıkça bileşik skor sırası):

| Doğrulama ağırlığı | Sıra |
|---|---|
| %30 | YOLO26n › YOLOX › YOLOv8n › YOLOv11n |
| **%50 (seçim)** | **YOLO26n** › YOLOv8n › YOLOX › YOLOv11n |
| %70 | YOLO26n (0,737) › YOLOv8n (0,733) › … |
| %90 | **YOLOv8n** › YOLO26n › … |

Yalnızca doğrulamaya (neredeyse) tam güvenirsek YOLOv8n öne geçer.

---

## 5. Nihai model

**YOLO26n** seçildi:

- **Genelleme:** Doğrulamadan teste en az düşen model (0,747 → 0,713). YOLOv8n 0,760 → 0,670.
- **Recall:** Kurtarmada kaçırılan insan, yanlış alarmdan pahalıdır. YOLO26n recall'da doğrulamada (0,759) ve testte (0,760) üst sıralarda.
- **Sisli test:** Yoğun sislide mAP50 0,804 (ikinci en iyi 0,728). İnsansız görüntülerde en az yanlış alarm.

**Sınırlar (dürüstçe):**

- Fark istatistiksel olarak anlamlı değil. "En iyi model" değil, "makul ve savunulabilir seçim" denmeli.
- YOLOv8n doğrulamada daha iyi (precision, yanlış alarm) ve daha hızlı (6,7 ms). Testin küçüklüğü bunu tersine çeviremez.
- Tek eğitim, tek tohum. 50 görüntülük test kümesinde sis sentetik; gerçek sisteki başarımı ölçmez.

---

## 6. Eğitim çıktıları

Eğitim sırasında Ultralytics'in kendi `val` çıktısı (672×672 dolgulu girdi, en iyi epoch). Bölüm 2'deki sayılardan farklıdır, [Yöntem notları](#7-yöntem-notları)'na bakın.

| Model | En iyi epoch | mAP50 | mAP50-95 | Precision | Recall |
|---|---|---|---|---|---|
| YOLO26n | 56 / 76 | 0,779 | 0,467 | 0,780 | 0,698 |
| YOLOv11n | 50 / 70 | 0,784 | 0,446 | 0,792 | 0,698 |
| YOLOv8n | 79 / 99 | 0,802 | 0,472 | 0,821 | 0,737 |
| YOLOX-s-lite | 49 / 100 | 0,768 (AP50, COCO) | 0,458 | | |

YOLOX'un sayıları kendi COCO değerlendiricisindendir; diğerleriyle doğrudan karşılaştırılmaz. Karşılaştırma için Bölüm 2–3'teki ortak değerlendirici kullanıldı.

---

## 7. Yöntem notları

- **Neden ortak değerlendirici:** Ultralytics `val` ve YOLOX'un COCO değerlendirmesi AP'yi biraz farklı hesaplar. Hepsi aynı kodla (`scripts/evaluation/compare_models.py`) ölçüldü.
- **672 girdi bulgusu:** Ultralytics `val`, 640×640 karoyu 672×672'ye gri dolguyla taşır. Aynı model 640 düz girdide 0,706, 672'de 0,742 veriyor (E0 modeliyle ölçüldü). Bu yüzden eğitim çıktısı sayıları (Bölüm 6) ortak değerlendiricinin sayılarından (Bölüm 2) yüksek çıkar. Sistem gerçekte 640 düz girdiyle çalışır.
- **YOLOX eşit koşulda değil:** Parametresi 3,5 kat fazla, eğitim tarifi farklı (SGD, EMA, patience yok). Adil bir "mimari" karşılaştırması değil, "hazır tarifleriyle" bir karşılaştırmadır.
- **Güven aralıkları** görüntüler yeniden örneklenerek hesaplandı; eğitim tekrarının varyansını içermez.

---

## Klasörler

```
comparison/    Ortak değerlendirici çıktıları: val_<model>.json, test_<model>.json,
               latency_<model>.json, rapor.md (tüm tablolar), secim.md (seçim çıktısı)
training/      Model başına eğitim çıktısı: metrics.csv, README.md, egitim/ (eğriler, args.yaml)
```

Yeniden üretme: [`scripts/README.md`](../scripts/README.md) içinde `compare_models.py`. Ağırlıklar repoya girmez, yalnızca nihai model [`weights/`](../weights/README.md) altındadır. Eski deneyler (E0–E5): [`archive/`](../archive/experiments/README.md).
