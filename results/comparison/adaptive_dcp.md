# Uyarlanan DCP deneyi

Ağırlık: `yolo26n_final.pt`. Süre: 60 sn.

## 1. Doğrulamada seçilen omega (sisli karolar, mAP50)

| Sis düzeyi | Karo | Ham | 0.50 | 0.65 | 0.80 | 0.90 | 0.95 | Seçilen |
|---|---|---|---|---|---|---|---|---|
| hafif | 83 | 0.811 | 0.815 | 0.818 | 0.795 | 0.800 | 0.808 | 0.65 |
| orta | 41 | 0.732 | 0.765 | 0.778 | 0.782 | 0.771 | 0.763 | 0.80 |
| yoğun | 49 | 0.787 | 0.776 | 0.772 | 0.785 | 0.770 | 0.761 | ham |

## 2. Test kümesi

Ölçülen sis düzeyi: hafif 14, orta 12, yoğun 10, net 14 (net kareye giderme uygulanmaz).

| Yöntem | Küme | mAP50 | Recall | Precision | F1 | Yanlış alarm/görüntü |
|---|---|---|---|---|---|---|
| ham | tüm 50 | 0.698 | 0.760 | 0.613 | 0.679 | 1.88 |
| ham | sisli 36 | 0.713 | 0.759 | 0.640 | 0.694 | 1.72 |
| sabit | tüm 50 | 0.648 | 0.699 | 0.578 | 0.633 | 2.00 |
| sabit | sisli 36 | 0.644 | 0.676 | 0.590 | 0.630 | 1.89 |
| uyarlanan | tüm 50 | 0.681 | 0.730 | 0.584 | 0.649 | 2.04 |
| uyarlanan | sisli 36 | 0.689 | 0.717 | 0.598 | 0.652 | 1.94 |

Fark (eşli bootstrap, sisli görüntüler, mAP50, %95 aralık):

- sabit − ham: -0.069 [-0.106, -0.029]
- uyarlanan − ham: -0.024 [-0.062, +0.017]

Kabul kuralı (≥ +0,03 ve aralık 0'ın üstünde): uyarlanan **KABUL EDİLMEDİ, ham kalır**.
