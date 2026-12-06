# Model sonuçları ve deneyler

Tüm eğitim denemeleri bu klasörde. Her deney klasöründe `metrics.csv` (doğrulama alt kümelerinde ölçümler) ve `egitim/` (eğitim eğrileri, `args.yaml`, `results.csv`) bulunur. Eğitilmiş ağırlıklar (`egitim/weights/best.pt`) yerel klasörlerde bulunur; `.gitignore` gereği git'e girmezler.

## Karar kuralı
Bir değişiklik, E0 ile aynı doğrulama kümesinde genel mAP50'yi **en az 0,03** artırmadıkça kazanç sayılmaz. Alt küme farkları (ör. karanlık koşul) tek eğitimle güvenilir değildir; kararlar genel, SARD temiz, HERIDAL temiz ve eşleştirilmiş koşul ölçümüne göre verilir.

## Özet

| Deney | Klasör | Değişiklik | Genel mAP50 | SARD temiz | HERIDAL temiz | Karar |
|---|---|---|---|---|---|---|
| E0 (temel) | `E0_baseline/` | Colab ile aynı ayarlar, yerel GPU | **0,743** | 0,776 | 0,777 | **Nihai model** |
| E0_mosaic | `E0_mosaic/` | mosaic 0,5, close_mosaic 20, patience 100 | 0,710 | 0,749 | 0,778 | Alınmadı |
| E1a flipud | `E1a_flipud/` | flipud 0,5 | 0,693 | 0,692 | 0,803 | Alınmadı |
| E2a cls | `E2a_cls/` | cls kayıp ağırlığı 1,0 | 0,697 | 0,706 | 0,755 | Alınmadı |
| E4 (ek veri) | `E4_light/` | E0 verisi + Cyprus, Manipal, WiSARD karoları | 0,715 | 0,717 | 0,795 | Alınmadı |

Nihai çıkarım yöntemi: E0 + 640×640 karolarla dilimleme (adım 512), NMS IoU 0,3, conf 0,25. Tam kare sonuçları ve yöntem karşılaştırmaları için [`../docs/COMPARISON.md`](../docs/COMPARISON.md).

## Deneylerin ayrıntısı

**E0 (temel) ve yolo26s/yolo26n seçimi.** Colab'da yolo26s ve yolo26n aynı veri ve ayarlarla eğitildi. yolo26n genel mAP50'de 0,732'ye karşılık 0,719 ile önde (fark 0,013, karar eşiğinin altında); her doğrulama alt kümesinde eşit veya yüksek ve yaklaşık iki kat hızlı. Bu yüzden yolo26n seçildi. yolo26s yerelde eğitilmedi; gerekçe [`../docs/COMPARISON.md`](../docs/COMPARISON.md) içinde.

**E0_mosaic.** Mozaik artırmayı azaltıp eğitimi uzatma denemesi. Genel mAP50 0,033 düştü; SARD sis ve karanlık koşullarında belirgin geriledi. Kazanç yok, alınmadı.

**E1a flipud.** Dikey çevirme eklendi. HERIDAL temiz (+0,026) ve HERIDAL karanlık-iyi (+0,086) iyileşti; ama SARD temiz (−0,084) ve genel mAP50 (−0,050) düştü. Karar kuralı sağlanmadığı için alınmadı.

**E2a cls.** Sınıf kayıp ağırlığı 1,0'a çıkarıldı. Genel mAP50 0,046 düştü; tek sınıflı problemde kazanç beklenmiyordu. Alınmadı.

**E4 (ek veri).** E0 verisine Cyprus (58 karo), Manipal (66 karo) ve WiSARD (979 karo) eklendi. Genel mAP50 0,028 düştü; SARD temiz −0,059, HERIDAL temiz +0,018. En iyi doğrulama epoch'u 48, eğitim 71. epoch'ta erken durdu. Karar kuralı sağlanmadığı için alınmadı. Bu karşılaştırma tile düzeyinde; E0 + dilimleme ile E4 + dilimleme karşılaştırması henüz yapılmadı. WiSARD'ın kullanım izni netleşene kadar bu sonuç yalnızca karşılaştırma amaçlıdır.

## Klasörler
```
E0_baseline/       metrics.csv, egitim/
E0_mosaic/         metrics.csv, egitim/
E1a_flipud/        metrics.csv, egitim/
E2a_cls/           metrics.csv, egitim/
E4_light/          metrics.csv, egitim/
colab_reference/   Colab eğitim günlükleri ve yerel ölçümler (yolo26n, yolo26s)
tiling/            Dilimleme çıkarımı karşılaştırmaları (compare, sweep, variants, map)
```
