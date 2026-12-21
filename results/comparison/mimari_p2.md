# Mimari deneyi: P2 başlığı

YOLO26n ile aynı veri ve ayarlar (100 epoch, patience 20, tohum 42, önceden eğitilmiş yolo26n.pt aktarımı). Tek fark `scripts/training/configs/yolo26-p2.yaml`: 160×160 haritada ek P2 tespit başlığı. Eğitim 91 epoch sürdü, en iyi epoch 71. Ölçüm ortak değerlendiriciyle, eşik 0,25, aynı karolar ve aynı test görüntüleri.

| Küme | Model | mAP50 [%95] | Recall | Precision | F1 | Yanlış alarm |
|---|---|---|---|---|---|---|
| Doğrulama | YOLO26n | 0,753 [0,718–0,787] | 0,759 | 0,701 | 0,729 | 0,40 |
| Doğrulama | YOLO26n-P2 | 0,752 [0,719–0,784] | 0,712 | 0,753 | 0,732 | 0,29 |
| Test | YOLO26n | 0,698 [0,622–0,776] | 0,760 | 0,616 | 0,680 | 1,88 |
| Test | YOLO26n-P2 | 0,683 [0,610–0,762] | 0,740 | 0,671 | 0,704 | 1,42 |

Boyuta göre recall, eşik 0,25:

| Küme | Model | 16–32 px | 32–64 px | 64 px üstü |
|---|---|---|---|---|
| Doğrulama | YOLO26n | 44/73 = 0,60 | 275/369 = 0,75 | 192/230 = 0,83 |
| Doğrulama | YOLO26n-P2 | 40/73 = 0,55 | 259/369 = 0,70 | 180/230 = 0,78 |
| Test | YOLO26n | yok | 65/92 = 0,71 | 84/104 = 0,81 |
| Test | YOLO26n-P2 | yok | 63/92 = 0,68 | 82/104 = 0,79 |

Maliyet, RTX 5060, fp16, batch 16: 1,58 ms/karo yerine 2,28 ms/karo.

Sonuç: P2 küçük insanlarda recall'u artırmadı, düşürdü. mAP50 eşit, precision biraz yüksek, recall düşük. Gecikme yaklaşık %45 arttı. Kabul edilmedi.

Not: Ultralytics'in kendi `val` çıktısı P2 için 0,773 gösterdi. O yol karoları 672'ye dolgular ve temel model için de ayrı bir değer verir; ortak değerlendiriciyle fark yoktur. İki yolun sayıları karıştırılmamalı.
