# Model karsilastirmasi — yolov8n

## Bu denemede ne degisti
Yeni veri setinde (yeni_dataset) yolov8n, E0 ile ayni nihai ayarlarla egitildi.

## Ayarlar
- Veri: `C:\Users\berke\Desktop\yeni_dataset`
- Donanim: NVIDIA GeForce RTX 5060 Laptop GPU, Ultralytics 8.4.212
- batch=16, close_mosaic=10, degrees=0.0, device=0, epochs=100, fliplr=0.5, flipud=0.0, hsv_h=0.015, hsv_s=0.7, hsv_v=0.4, imgsz=640, mixup=0.0, mosaic=1.0, optimizer=auto, patience=20, scale=0.5, seed=42, translate=0.1, workers=4

## Egitim
- 99 epoch, en iyi epoch 79, egitim suresi ~29 dk (son oturum)

## Sonuclar (best.pt)

| alt kume | precision | recall | mAP50 | mAP50-95 |
|---|---|---|---|---|
| genel | 0.821 | 0.737 | 0.802 | 0.472 |
| sard_tumu | 0.844 | 0.717 | 0.800 | 0.448 |
| sard_temiz | 0.851 | 0.719 | 0.793 | 0.458 |
| sard_sis_iyi | 0.829 | 0.707 | 0.785 | 0.440 |
| sard_sis_ham | 0.886 | 0.726 | 0.831 | 0.444 |
| heridal_tumu | 0.819 | 0.753 | 0.812 | 0.518 |
| heridal_temiz | 0.817 | 0.761 | 0.798 | 0.536 |
| heridal_sis_iyi | 0.828 | 0.746 | 0.809 | 0.496 |
| heridal_sis_ham | 0.870 | 0.798 | 0.850 | 0.523 |
| egitim_sard_temiz | 0.989 | 0.968 | 0.991 | 0.708 |
| egitim_heridal_temiz | 0.962 | 0.982 | 0.987 | 0.741 |

## Egitim-val farki (temiz, mAP50)
- sard: egitim 0.991 / val 0.793
- heridal: egitim 0.987 / val 0.798

## Ise yarayan bulgular
_Deney incelendikten sonra doldurulacak._
