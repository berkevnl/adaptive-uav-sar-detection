# Model karsilastirmasi — yolo11n

## Bu denemede ne degisti
Yeni veri setinde (yeni_dataset) yolo11n, E0 ile ayni nihai ayarlarla egitildi.

## Ayarlar
- Veri: `C:\Users\berke\Desktop\yeni_dataset`
- Donanim: NVIDIA GeForce RTX 5060 Laptop GPU, Ultralytics 8.4.212
- batch=16, close_mosaic=10, degrees=0.0, device=0, epochs=100, fliplr=0.5, flipud=0.0, hsv_h=0.015, hsv_s=0.7, hsv_v=0.4, imgsz=640, mixup=0.0, mosaic=1.0, optimizer=auto, patience=20, scale=0.5, seed=42, translate=0.1, workers=4

## Egitim
- 70 epoch, en iyi epoch 50, egitim suresi ~22 dk (son oturum)

## Sonuclar (best.pt)

| alt kume | precision | recall | mAP50 | mAP50-95 |
|---|---|---|---|---|
| genel | 0.792 | 0.698 | 0.784 | 0.446 |
| sard_tumu | 0.857 | 0.690 | 0.784 | 0.440 |
| sard_temiz | 0.850 | 0.684 | 0.781 | 0.454 |
| sard_sis_iyi | 0.892 | 0.751 | 0.776 | 0.442 |
| sard_sis_ham | 0.739 | 0.743 | 0.800 | 0.418 |
| heridal_tumu | 0.720 | 0.713 | 0.777 | 0.457 |
| heridal_temiz | 0.682 | 0.717 | 0.774 | 0.466 |
| heridal_sis_iyi | 0.765 | 0.662 | 0.747 | 0.425 |
| heridal_sis_ham | 0.746 | 0.787 | 0.829 | 0.494 |
| egitim_sard_temiz | 0.962 | 0.895 | 0.952 | 0.607 |
| egitim_heridal_temiz | 0.903 | 0.863 | 0.956 | 0.646 |

## Egitim-val farki (temiz, mAP50)
- sard: egitim 0.952 / val 0.781
- heridal: egitim 0.956 / val 0.774

## Ise yarayan bulgular
_Deney incelendikten sonra doldurulacak._
