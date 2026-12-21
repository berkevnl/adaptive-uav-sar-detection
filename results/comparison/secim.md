## Nihai model seçimi

Seçim ölçütü: her kümede (doğrulama, test) mAP50, recall ve F1'in ortalaması; iki kümenin ortalaması.
Aralıklar, görüntüler yeniden örneklenerek (2000 tur, aynı örnek tüm modellere) hesaplandı.

| Model | Bileşik skor [%95 GA] | Doğrulama (mAP50 / R / F1) | Test (mAP50 / R / F1) | Farkın %95 GA'sı (lidere göre) |
|---|---|---|---|---|
| yolo26n | 0.730 [0.692–0.762] | 0.753 / 0.759 / 0.729 | 0.698 / 0.760 / 0.680 | (lider) |
| yolov8n | 0.715 [0.675–0.749] | 0.779 / 0.741 / 0.760 | 0.668 / 0.694 / 0.648 | -0.018 … +0.051 |
| yolox_s_lite | 0.712 [0.670–0.747] | 0.756 / 0.759 / 0.713 | 0.682 / 0.735 / 0.625 | -0.014 … +0.051 |
| yolo11n | 0.705 [0.670–0.737] | 0.755 / 0.747 / 0.719 | 0.628 / 0.776 / 0.603 | -0.005 … +0.054 |

**Lider:** yolo26n (bileşik skor 0.730).
Fark aralığı 0'ı içeren (ayırt edilemeyen) modeller: yolov8n, yolox_s_lite, yolo11n.

Eşitlik bozucu sıra (bu sıra Ultralytics sonuçları görüldükten sonra, YOLOX sonuçlarından önce belirlendi; bkz. results/README.md):
1. Doğrulama ile test skoru arasındaki fark küçük olan (daha tutarlı); fark 0,01'den az ise eşit sayılır.
2. Eşitse tek 640×640 karede daha düşük çıkarım süresi.

| Model | Doğrulama–test farkı | Çıkarım (ms, medyan) |
|---|---|---|
| yolo26n | 0.034 | 9.95 |
| yolov8n | 0.090 | 6.69 |
| yolox_s_lite | 0.062 | 17.76 |
| yolo11n | 0.072 | 9.19 |

Seçim: **yolo26n**.