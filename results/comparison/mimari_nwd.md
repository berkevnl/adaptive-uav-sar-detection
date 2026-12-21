# Mimari deneyi: NWD kutu kaybı

YOLO26n ile aynı mimari, veri ve ayarlar (100 epoch, patience 20, tohum 42, önceden eğitilmiş yolo26n.pt). Tek fark kutu kaybı: `0,5 × (1 − CIoU) + 0,5 × (1 − NWD)`, NWD piksel cinsinden, C = 12,8 (`scripts/training/nwd.py`). Eğitim 85 epoch sürdü, en iyi epoch 65. Eğitim bellek baskısı nedeniyle 23. epoch'ta kesildi ve `last.pt`'den devam ettirildi; devam eden koşu kesintisiz koşuyla birebir aynı olmayabilir. Ölçüm ortak değerlendiriciyle, eşik 0,25.

| Küme | Model | mAP50 [%95] | Recall | Precision | F1 | Yanlış alarm | Fark mAP50 [%95] |
|---|---|---|---|---|---|---|---|
| Doğrulama | YOLO26n | 0,753 [0,718–0,787] | 0,759 | 0,701 | 0,729 | 0,40 | |
| Doğrulama | YOLO26n + NWD | 0,731 [0,695–0,766] | 0,725 | 0,713 | 0,719 | 0,36 | −0,022 [−0,046, +0,002] |
| Test | YOLO26n | 0,698 [0,622–0,776] | 0,760 | 0,616 | 0,680 | 1,88 | |
| Test | YOLO26n + NWD | 0,720 [0,652–0,787] | 0,776 | 0,598 | 0,676 | 2,04 | +0,022 [−0,027, +0,074] |

Boyuta göre recall, eşik 0,25:

| Küme | Model | 16–32 px | 32–64 px | 64 px üstü |
|---|---|---|---|---|
| Doğrulama | YOLO26n | 44/73 = 0,60 | 275/369 = 0,75 | 192/230 = 0,83 |
| Doğrulama | YOLO26n + NWD | 38/73 = 0,52 | 256/369 = 0,69 | 194/230 = 0,84 |
| Test | YOLO26n | yok | 65/92 = 0,71 | 84/104 = 0,81 |
| Test | YOLO26n + NWD | yok | 66/92 = 0,72 | 86/104 = 0,83 |

Sonuç: NWD'nin hedeflediği 16–32 px recall'u 0,60'tan 0,52'ye düştü, doğrulama mAP50'si düştü. Testteki +0,022 güven aralığı sıfırı kapsıyor ve testte bu boyutta insan yok. Kabul edilmedi.
