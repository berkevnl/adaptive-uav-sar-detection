# Karşılaştırma ve nihai yapılandırma

> **Bu sayfa:** Ana modelin (E0) neden seçildiğini, deneylerin sonuçlarını ve iyileştirme kararlarının gerekçesini özetler.

## Kısaca

- **Ana model:** E0 (yolo26n). Genel mAP50 0,743.
- **Araştırma modeli:** E5 (yalnızca temiz veri). Genel mAP50 0,579; ana model olamadı.
- **İyileştirme:** Ham modelin üzerine çıkamadı. Pilot küme gerçek veri değildir.

---

## Nihai yapılandırma

| Bileşen | Değer |
|---|---|
| Model | E0 (yolo26n, COCO ön eğitimli, tek sınıf `human`) |
| Ağırlık | `weights/e0_best.pt` (repoda; E0 eğitiminin en iyi epoch'u) |
| Eğitim | 640 karo, batch 16, seed 42, epochs 100, patience 20 (66. epoch'ta durdu, en iyi 46. epoch), mosaic 1,0, close_mosaic 10, fliplr 0,5, scale 0,5, translate 0,1 |
| Veri | 3.300 karo (train 2.750 / val 550). Ayrıntı: [DATASET.md](DATASET.md) |
| Çıkarım | Dilimleme, 640×640 karo, adım 512 (%20 bindirme), NMS IoU 0,3, conf 0,25 |

---

## Model seçimi: yolo26n ve yolo26s

Aynı veri ve ayarlarla Colab'da iki model eğitildi; yerelde ölçüldü.

| Ölçüt | YOLO26s | **YOLO26n** |
|---|---|---|
| Genel mAP50 / mAP50-95 | 0,719 / 0,425 | **0,732** / 0,428 |
| Genel precision / recall | 0,706 / 0,657 | **0,764** / 0,663 |
| SARD temiz mAP50 | 0,742 | **0,774** |
| HERIDAL temiz mAP50 | 0,764 | **0,785** |
| Kare başına çıkarım (RTX 5060 Laptop) | ~5,4 ms | **~2,5 ms** |

yolo26n, ölçülen her doğrulama alt kümesinde yolo26s'ten yüksek ya da eşit ve yaklaşık iki kat hızlı. Genel mAP50 farkı 0,013; karar eşiği olan 0,03'ün altında, bu nedenle tek başına kesin bir üstünlük değil. Seçimi hız ve tutarlılık destekliyor. Her model tek seed ile ölçüldü; eğitim rastgeleliği içindeki yeri bilinmiyor.

yolo26s yerelde eğitilmedi: daha yüksek doğruluk sağlamadı ve yaklaşık iki kat yavaştı.

---

## Deney özeti

Ayrıntılı metrikler: [archive/experiments/README.md](experiments/README.md).

| Deney | Değişiklik | Genel mAP50 | Karar |
|---|---|---|---|
| **E0 (temel)** | — | **0,743** | **Ana model** |
| E5 (temiz veri) | Yalnızca temiz karolar (2.000 train / 400 val) | 0,579 | Araştırma modeli |
| E0_mosaic | mosaic 0,5, close_mosaic 20, patience 100 | 0,710 | Alınmadı (arşiv) |
| E1a_flipud | flipud 0,5 | 0,693 | Alınmadı (arşiv) |
| E2a_cls | cls 1,0 | 0,697 | Alınmadı (arşiv) |
| E4 (ek veri) | E0 + Cyprus, Manipal, WiSARD karoları | 0,715 | Alınmadı (arşiv) |

**Karar kuralı:** Genel mAP50 farkı en az 0,03 olmadan kazanç sayılmaz. Koşul alt kümeleri ayarlar arasında 0,12'ye kadar oynadığı için tek başına karar ölçütü değildir.

### E5: neden temiz veriyle eğitildi?

Amaç, iyileştirme yönteminin etkisini bozulmamış veriyle eğitilmiş bir modelde ayrıca ölçmekti. Bozulmuş karolarla eğitilmiş E0, iyileştirmeyi kısmen "öğrenmiş" olabilir; bu durumda DCP ya da CLAHE'nin ek etkisini ayırt etmek zorlaşır. E5, sis ve karanlık karo içermez; iyileştirmenin etkisi bu modelde doğrudan görülebilir.

**Sonuç:** E5, E0'ın gerisinde kaldı (temiz SARD 0,711'e karşılık 0,776; temiz HERIDAL 0,753'e karşılık 0,777). WiSARD doğrulama karolarında 0,386 mAP50 ile en zayıf alt küme. Bu nedenle E0 ana model olarak kaldı.

**Veri:** SARD ve HERIDAL temiz karoları (1.210 train, 242 val) ile WiSARD'dan sahne bazında bölünmüş temiz karolar (790 train, 158 val). WiSARD kullanımı lisans teyidi bekliyor. Ayrıntı: [DATASET.md](DATASET.md).

---

## Uyarlanabilir iyileştirme: ablasyon ve pilot

Tüm sayılar ve yöntemler: [ENHANCEMENT.md](../docs/SCRIPTS.md#iyileştirme-modülleri). Burada karar özeti:

| Ölçüm | Yöntem | Sonuç | Karar |
|---|---|---|---|
| E0, sentetik ablasyon | Adaptif | Sis 0,651 ve karanlık 0,472; ham 0,674 ve 0,493'ün altında | Varsayılan değil |
| E0, sentetik ablasyon | Korumalı | Sis 0,663, karanlık 0,479; yanlış alarm arttı | Deneysel, ana hatta yok |
| E0, sentetik ablasyon | Füzyon | Sis +0,001, karanlık +0,003 (gürültü düzeyi) | Deneysel, ana hatta yok |
| E5, sentetik ablasyon | Adaptif | Sis +0,03 (0,530 → 0,560); genel E0'ın altında | Ana model değil |
| Üretilmiş pilot (20 görüntü) | Füzyon | Sisli +0,035 (tek karşılaştırmada güven aralığı sıfırı dışarıda); karanlık ham ile eşit | Doğrulanmadı, deneysel |

### Üretilmiş pilot

E0, 10 sisli ve 10 karanlık görüntü; mAP50 ve operasyon noktası conf 0,25.

| Koşul | Yöntem | mAP50 | Recall | Precision | Yanlış alarm/kare | Ham'a göre fark [%95 güven aralığı] |
|---|---|---|---|---|---|---|
| Sisli | Ham | 0,880 | 0,895 | 0,823 | 1,10 | — |
| Sisli | Adaptif | 0,889 | 0,895 | 0,761 | 1,60 | +0,010 [−0,054, +0,079] |
| Sisli | Korumalı | 0,878 | 0,895 | 0,739 | 1,80 | +0,000 [−0,062, +0,064] |
| Sisli | Füzyon | 0,914 | 0,895 | 0,797 | 1,30 | **+0,035 [+0,004, +0,080]** |
| Karanlık | Ham | 0,653 | 0,596 | 0,633 | 1,80 | — |
| Karanlık | Adaptif | 0,620 | 0,577 | 0,682 | 1,40 | −0,034 [−0,095, +0,018] |
| Karanlık | Korumalı | 0,641 | 0,635 | 0,623 | 2,00 | −0,010 [−0,038, +0,011] |
| Karanlık | Füzyon | 0,647 | 0,577 | 0,682 | 1,40 | −0,005 [−0,066, +0,075] |

- Ham modelin ortalama süresi ilk karenin ısınmasından etkilendiği için bu ölçümde güvenilir değil; diğer yöntemlerde ~105–140 ms.
- Pilot küme yapay zekâ aracıyla üretildi ve elle etiketlendi. Gerçek sis ve gece verisi değildir; yalnızca yöntemleri aynı görüntüler üzerinde karşılaştırmak için kullanıldı.
- Dokuz karşılaştırmadan yalnızca biri güven aralığı dışına çıktı. Çoklu karşılaştırma düzeltmesi yapıldığında bu fark kanıt sayılmaz.

Korumalı mod ve füzyon yalnızca `archive/experiments/` ile ablasyon betiğinde yer alır; ana hatta (`pipeline.py`) yoktur. Adaptif mod `--enhance adaptive` ile opsiyonel olarak çalıştırılabilir.

---

## E4 karar kuralı (önceden belirlendi)

- **Karar kümeleri:** ana doğrulama (HERIDAL + SARD, 465 kare) ve eğitimde geçmeyen 4 HERIDAL sahnesi (32 kare).
- E4, E0'ı doğrulamada mAP50 farkı en az +0,03 ile geçmeli ve 32 kareli HERIDAL holdout'ta geriye gitmemeli. Aksi halde E0 nihai kalır.
- Karşılaştırma aynı dilimleme ayarlarıyla yapılır (640 karo, adım 512, NMS 0,3, conf 0,25).
- **Sonuç:** Karar kuralı sağlanmadı; E4 tile düzeyinde 0,028 geride. E0 + dilimleme ile E4 + dilimleme karşılaştırması henüz yapılmadı.
- WiSARD izni netleşmezse E4 yalnızca karşılaştırma amaçlıdır ve WiSARD'dan türeyen çıktılar silinir.

---

## Çıkarım yöntemi (E0, tam kare, 465 doğrulama karesi)

| Yöntem | Recall | Precision | Kare başına yanlış alarm |
|---|---|---|---|
| Tek geçiş (karo yok) | 0,314 | 0,396 | 1,21 |
| Dilimleme 640/512, NMS 0,5, conf 0,25 | 0,767 | 0,468 | 2,20 |
| **Dilimleme 640/512, NMS 0,3, conf 0,25 (nihai)** | 0,762 | 0,493 | 1,98 |
| Dilimleme, NMS 0,3, conf 0,35 | 0,733 | 0,567 | 1,42 |

Denenip alınmayanlar: adım 448 (kazanç yok), TTA (precision 0,38), 800 px ikinci ölçek (recall +0,03, yanlış alarm +0,75).

Conf eşiği mAP'i değiştirmez; bir dağıtım kararıdır. Ayarlar doğrulama kümesinde seçildiği için sonuçlar hafif iyimserdir.

### Tam kare mAP50 (dilimleme, NMS 0,3)

| Küme | Kare | mAP50 | Recall | Precision | Yanlış alarm/kare |
|---|---|---|---|---|---|
| HERIDAL doğrulama | 165 | 0,657 | 0,786 | 0,464 | 1,72 |
| SARD doğrulama | 300 | 0,675 | 0,753 | 0,504 | 2,13 |
| **Doğrulama toplam** | **465** | **0,671** | **0,762** | **0,493** | **1,98** |

---

## Açık kalanlar

- Gerçek sis ve gece İHA verisi yok. Hocanın drone çekimleri bu boşluğu dolduracak; bu veri gelene kadar iyileştirme kararı kesin değil.
- Üretilmiş pilot küme (20 görüntü) gerçek dünya performansını göstermez.
- Gecikme Colab T4'te ölçüldü ([LATENCY.md](../docs/SCRIPTS.md#gecikme-ve-tensorrt-colab-t4)); İHA donanımında (ör. Jetson) ölçülmedi.
- E0 + dilimleme ile E4 + dilimleme karşılaştırması yapılmadı.
