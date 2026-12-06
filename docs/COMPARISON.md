# Karşılaştırma ve nihai yapılandırma

## Nihai yapılandırma
- **Model:** E0 (yolo26n, COCO ön eğitimli, tek sınıf `human`). Ağırlık `model_results/E0_baseline/egitim/weights/best.pt`; yerel klasörde var, git'e girmez (`.gitignore`).
- **Eğitim:** 640 karo, batch 16, seed 42, epochs 100, patience 20 (66. epoch'ta durdu, en iyi 46. epoch), mosaic 1,0, close_mosaic 10, fliplr 0,5, scale 0,5, translate 0,1.
- **Veri:** 3.300 karo (train 2.750 / val 550). Ayrıntı: [DATASET.md](DATASET.md).
- **Çıkarım:** dilimleme, 640×640 karo, adım 512 (%20 bindirme), NMS IoU 0,3, conf 0,25.

## Model seçimi: yolo26n ve yolo26s
Aynı veri ve ayarlarla Colab'da iki model eğitildi; yerelde ölçüldü.

| Ölçüt | YOLO26s | YOLO26n |
|---|---|---|
| Genel mAP50 / mAP50-95 | 0,719 / 0,425 | **0,732** / 0,428 |
| Genel precision / recall | 0,706 / 0,657 | **0,764** / 0,663 |
| SARD temiz mAP50 | 0,742 | **0,774** |
| HERIDAL temiz mAP50 | 0,764 | **0,785** |
| Kare başına çıkarım (RTX 5060 Laptop) | ~5,4 ms | **~2,5 ms** |

yolo26n, ölçülen her doğrulama alt kümesinde yolo26s'ten yüksek ya da eşit ve yaklaşık iki kat hızlı. Genel mAP50 farkı 0,013; karar eşiği olan 0,03'ün altında, dolayısıyla tek başına kesin bir üstünlük değil. Seçimi hız ve tutarlılık destekliyor. Her model tek seed ile ölçüldü, eğitim rastgeleliği içindeki yeri bilinmiyor.

yolo26s yerelde eğitilmedi; gerekçe bu tablo. Daha yüksek doğruluk sağlamadığı ve yaklaşık iki kat yavaş olduğu için seçilmedi.

## Deney özeti
Ayrıntılı metrikler ve eğitim çıktıları: [`model_results/README.md`](../model_results/README.md).

| Deney | Değişiklik | Genel mAP50 | Karar |
|---|---|---|---|
| E0 (temel) | — | 0,743 | Nihai |
| E0_mosaic | mosaic 0,5, close_mosaic 20, patience 100 | 0,710 | Alınmadı |
| E1a_flipud | flipud 0,5 | 0,693 | Alınmadı |
| E2a_cls | cls 1,0 | 0,697 | Alınmadı |
| E4 (ek veri) | E0 + Cyprus, Manipal, WiSARD karoları | 0,715 | Alınmadı |

Karar kuralı: genel mAP50 farkı en az 0,03 olmadan kazanç sayılmaz. Koşul alt kümeleri ayarlar arasında 0,12'ye kadar oynadığı için tek başına karar ölçütü değildir.

## E4 karar kuralı (önceden belirlendi)
- **Karar kümeleri:** ana doğrulama (HERIDAL + SARD, 465 kare) ve eğitimde geçmeyen 4 HERIDAL sahnesi (32 kare).
- E4, E0'ı doğrulamada mAP50 farkı en az +0,03 ile geçmeli ve 32 kareli HERIDAL holdout'ta geriye gitmemeli. Aksi halde E0 nihai kalır.
- Karşılaştırma aynı dilimleme ayarlarıyla (640 karo, adım 512, NMS 0,3, conf 0,25) yapılır.
- **Sonuç:** Karar kuralı sağlanmadı; E4 tile düzeyinde 0,028 geride. E0 + dilimleme ile E4 + dilimleme karşılaştırması henüz yapılmadı.
- WiSARD izni netleşmezse E4 yalnızca karşılaştırma amaçlıdır ve WiSARD'dan türeyen çıktılar silinir.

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
| Doğrulama toplam | 465 | 0,671 | 0,762 | 0,493 | 1,98 |

## Açık kalanlar
- Bağımsız test kümesi yok.
- Gecikme hedef cihazda (T4) ölçülmedi.
