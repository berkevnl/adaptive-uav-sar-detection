# Eski deneyler (E0–E5, T4)

> **Arşiv:** Yeni veri setiyle yapılan dört modelli karşılaştırmadan ([`docs/RESULTS.md`](../../docs/RESULTS.md)) önceki deneyler: eski karma veri setinde E0 (yolo26n), E5 ve ayar denemeleri. Güncel sonuçlar değildir; yöntem notları ve geçmiş karar gerekçeleri için saklanır.

Her deney klasöründe `metrics.csv` (doğrulama alt kümelerinde ölçümler) ve `egitim/` (eğitim eğrileri, `args.yaml`, `results.csv`) bulunur.

**Ağırlıklar:** Ağırlıklar (`egitim/weights/*.pt`) yerelde kalır, repoya eklenmez.

**Karar kuralı:** Bir değişiklik, E0 ile aynı doğrulama kümesinde genel mAP50'yi **en az 0,03** artırmadıkça kazanç sayılmaz. Alt küme farkları tek eğitimle güvenilir değildir; kararlar genel, SARD temiz, HERIDAL temiz ve eşleştirilmiş koşul ölçümüne göre verilir.

---

## Özet

| Deney | Klasör | Değişiklik | Genel mAP50 | SARD temiz | HERIDAL temiz | Karar |
|---|---|---|---|---|---|---|
| **E0 (temel)** | `E0_baseline/` | Colab ile aynı ayarlar, yerel GPU | **0,743** | 0,776 | 0,777 | **Ana model** |
| E5 (temiz veri) | `E5_temiz/` | Yalnızca temiz karolar (2.000 train / 400 val) | 0,579 | 0,711 | 0,753 | Araştırma modeli |
| E0_mosaic | `archive/experiments/E0_mosaic/` | mosaic 0,5, close_mosaic 20, patience 100 | 0,710 | 0,749 | 0,778 | Alınmadı |
| E1a flipud | `archive/experiments/E1a_flipud/` | flipud 0,5 | 0,693 | 0,692 | 0,803 | Alınmadı |
| E2a cls | `archive/experiments/E2a_cls/` | cls kayıp ağırlığı 1,0 | 0,697 | 0,706 | 0,755 | Alınmadı |
| E4 (ek veri) | `archive/experiments/E4_light/` | E0 verisi + Cyprus, Manipal, WiSARD karoları | 0,715 | 0,717 | 0,795 | Alınmadı |

**Ölçüm notu:** Bu tablodaki karo düzeyi mAP50 değerleri Ultralytics `val`'ın varsayılan dikdörtgen girdisiyle (`rect=True`, 640×640 karo 672×672 gri dolguyla verilir) ölçüldü. Sistemin gerçekte kullandığı 640×640 düz girdide E0'ın genel karo mAP50'si 0,706'dır (aynı model, aynı veri; ayrıntı: [LATENCY.md](../../docs/SCRIPTS.md#gecikme-ve-tensorrt-colab-t4)). Deneyler aynı yolla karşılaştırıldığı için göreli sonuçlar geçerlidir.

Ana çıkarım yöntemi: E0 + 640×640 karolarla dilimleme (adım 512), NMS IoU 0,3, conf 0,25. Yöntem karşılaştırmaları: [ENHANCEMENT.md](../../docs/SCRIPTS.md#iyileştirme-modülleri) · [COMPARISON.md](../docs/COMPARISON_E0_E5.md).

---

## Deneylerin ayrıntısı

**E0 (temel) ve yolo26s/yolo26n seçimi.** Colab'da yolo26s ve yolo26n aynı veri ve ayarlarla eğitildi. yolo26n genel mAP50'de 0,732'ye karşılık 0,719 ile önde (fark 0,013, karar eşiğinin altında). Her doğrulama alt kümesinde eşit ya da yüksek ve yaklaşık iki kat hızlı; bu yüzden seçildi. Gerekçe: [COMPARISON.md](../docs/COMPARISON_E0_E5.md).

**E5 (temiz veriyle eğitim).** Sis ve karanlık karo görmeden, yalnızca temiz görüntülerle eğitilen model. Amaç, iyileştirmenin etkisini bozulmuş veriyle eğitilmiş bir modelde değil, temiz veriyle eğitilmiş bir modelde ölçmekti. Genel mAP50 E0'ın altında (0,579'a karşılık 0,743) ve temiz alt kümelerde de geride. E0 ana model olarak kaldı; E5 karşılaştırma amacıyla tutuldu. Veri: SARD ve HERIDAL temiz karoları ile WiSARD'dan sahne bazında bölünmüş temiz karolar. Ayrıntı: [DATASET.md](../../docs/DATASET.md).

**E0_mosaic.** Mozaik artırmayı azaltıp eğitimi uzatma denemesi. Genel mAP50 0,033 düştü; SARD sis ve karanlık koşullarında belirgin geriledi. Kazanç yok.

**E1a flipud.** Dikey çevirme eklendi. HERIDAL temiz (+0,026) ve HERIDAL karanlık-iyi (+0,086) iyileşti; SARD temiz (−0,084) ve genel mAP50 (−0,050) düştü. Karar kuralı sağlanmadı.

**E2a cls.** Sınıf kayıp ağırlığı 1,0'a çıkarıldı. Genel mAP50 0,046 düştü. Tek sınıflı problemde kazanç beklenmiyordu.

**E4 (ek veri).** E0 verisine Cyprus (58 karo), Manipal (66 karo) ve WiSARD (979 karo) eklendi. Genel mAP50 0,028 düştü; SARD temiz −0,059, HERIDAL temiz +0,018. Karar kuralı sağlanmadı. Karşılaştırma tile düzeyinde yapıldı; WiSARD kullanım izni netleşene kadar yalnızca karşılaştırma amaçlıdır.

**T4 gecikme (H4).** Eğitim deneyi değil, E0 ağırlığının Colab T4'te ölçümü (`T4_gecikme/`). Tek 640×640 girişte TensorRT FP16: ham sistem 4,6–4,8 ms, iyileştirmeli en kötü yol 19,5–24,3 ms (hedef ≤ 33 ms karşılandı); 1920×1080 tam kare dilimli modda ~22 ms (dinamik batch'li motor). n/s farkı TensorRT'de yalnızca 0,6 ms (4,45 ve 5,02 ms). FP16 doğruluk kaybı yok: aynı 640 girdide `.pt` 0,7062, TensorRT 0,7060. Yukarıdaki tablodaki karo mAP50 değerlerinden (672 girdili `val`) düşük görünmesinin nedeni girdi boyutudur, dışa aktarma değil. Ayrıntı: [LATENCY.md](../../docs/SCRIPTS.md#gecikme-ve-tensorrt-colab-t4).

---

## Klasörler

```
E0_baseline/   Eski ana model (yolo26n, karma veri): metrics.csv, egitim/
E5_temiz/      Yalnızca temiz veriyle eğitim: metrics.csv, egitim/, README.md
E0_mosaic/ E1a_flipud/ E2a_cls/ E4_light/   Ayar ve ek veri denemeleri
ablation*/ tiling/ colab_reference/        İyileştirme ablasyonları, dilimleme karşılaştırmaları, Colab günlükleri
```

Colab T4 gecikme ölçümü (E0 ağırlığı): [`results/T4_gecikme/`](../../results/T4_gecikme/).
