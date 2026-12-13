# E5 (yalnızca temiz veri) — yolo26n

## Bu denemede ne degisti
Eğitim verisi yalnızca temiz karolar (SARD/HERIDAL 1210 eğitim + WiSARD 790; doğrulama 242 + 158). Bozulmalı karo yok. Ayarlar E0 ile aynı.

## Ayarlar
- Veri: `<sgi_datasets>\temiz_dataset`
- Donanim: NVIDIA GeForce RTX 5060 Laptop GPU, Ultralytics 8.4.212
- batch=16, close_mosaic=10, degrees=0.0, device=0, epochs=100, fliplr=0.5, flipud=0.0, hsv_h=0.015, hsv_s=0.7, hsv_v=0.4, imgsz=640, mixup=0.0, mosaic=1.0, optimizer=auto, patience=20, scale=0.5, seed=42, translate=0.1, workers=4

## Egitim
- 46 epoch, en iyi epoch 26, egitim suresi ~13 dk (son oturum)

## Sonuclar (best.pt)

| alt kume | precision | recall | mAP50 | mAP50-95 |
|---|---|---|---|---|
| genel | 0.627 | 0.514 | 0.579 | 0.270 |
| sard_tumu | 0.851 | 0.583 | 0.711 | 0.395 |
| sard_temiz | 0.851 | 0.583 | 0.711 | 0.395 |
| heridal_tumu | 0.746 | 0.676 | 0.753 | 0.453 |
| heridal_temiz | 0.746 | 0.676 | 0.753 | 0.453 |
| egitim_sard_temiz | 0.906 | 0.850 | 0.915 | 0.526 |
| egitim_heridal_temiz | 0.865 | 0.812 | 0.896 | 0.579 |

## Egitim-val farki (temiz, mAP50)
- sard: egitim 0.915 / val 0.711
- heridal: egitim 0.896 / val 0.753

## Ise yarayan bulgular
_Deney incelendikten sonra doldurulacak._
