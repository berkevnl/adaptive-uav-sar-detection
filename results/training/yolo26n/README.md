# Model karsilastirmasi — yolo26n

## Bu denemede ne degisti
Yeni veri setinde (yeni_dataset) yolo26n, E0 ile ayni nihai ayarlarla egitildi.

## Ayarlar
- Veri: `C:\Users\berke\Desktop\yeni_dataset`
- Donanim: NVIDIA GeForce RTX 5060 Laptop GPU, Ultralytics 8.4.212
- batch=16, close_mosaic=10, degrees=0.0, device=0, epochs=100, fliplr=0.5, flipud=0.0, hsv_h=0.015, hsv_s=0.7, hsv_v=0.4, imgsz=640, mixup=0.0, mosaic=1.0, optimizer=auto, patience=20, scale=0.5, seed=42, translate=0.1, workers=4

## Egitim
- 76 epoch, en iyi epoch 56, egitim suresi ~29 dk (son oturum)

## Sonuclar (best.pt)

| alt kume | precision | recall | mAP50 | mAP50-95 |
|---|---|---|---|---|
| genel | 0.780 | 0.698 | 0.779 | 0.467 |
| sard_tumu | 0.838 | 0.680 | 0.787 | 0.454 |
| sard_temiz | 0.835 | 0.636 | 0.777 | 0.459 |
| sard_sis_iyi | 0.825 | 0.683 | 0.767 | 0.459 |
| sard_sis_ham | 0.923 | 0.690 | 0.823 | 0.446 |
| heridal_tumu | 0.706 | 0.737 | 0.771 | 0.494 |
| heridal_temiz | 0.728 | 0.757 | 0.800 | 0.519 |
| heridal_sis_iyi | 0.688 | 0.746 | 0.748 | 0.474 |
| heridal_sis_ham | 0.715 | 0.731 | 0.765 | 0.489 |
| egitim_sard_temiz | 0.974 | 0.936 | 0.978 | 0.646 |
| egitim_heridal_temiz | 0.944 | 0.939 | 0.975 | 0.694 |

## Egitim-val farki (temiz, mAP50)
- sard: egitim 0.978 / val 0.777
- heridal: egitim 0.975 / val 0.800

## Ise yarayan bulgular
_Deney incelendikten sonra doldurulacak._

## Nihai ağırlık
- `weights/yolo26n_final.pt`: en iyi epoch (56). `run.py` bunu varsayılan olarak kullanır.
- Diğer modellerin ağırlıkları repoda yoktur.
