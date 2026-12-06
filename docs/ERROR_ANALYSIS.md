# Hata analizi

Ölçüm: conf 0,25, IoU 0,5, 673 insan (doğrulama). Tam tablolar için analiz çıktıları `model_results/` altında.

## Kaçan insanlar

| Model | Toplam recall | Recall (conf 0,05) | İnsansız karoda alarm |
|---|---|---|---|
| yolo26s | 0,695 | 0,808 | 11 / 55 |
| yolo26n | 0,672 | 0,785 | 7 / 55 |

**Boyut:** Küçük insanlar (0–24 px, HERIDAL) en çok kaçan grup. yolo26n'de recall 0,545; conf 0,05'te 0,818. SARD'da 24–32 px aralığı da zayıf (0,250).

**Koşul:** En düşük recall karanlık ve iyileştirilmemiş görüntülerde. yolo26n'de SARD karanlık-ham 0,576, karanlık-iyi 0,588; HERIDAL karanlık-ham 0,476.

**Kaynak:** SARD'ın 892–1129 kare bloğu (0,643) ve 1264–1336 bloğu (0,346) zayıf; HERIDAL'da BRS grubu (0,400) zayıf.

## Yanlış alarmlar (yolo26n)
En sık yanlış alarm arka plan öğelerinden geliyor: SARD'da 64, HERIDAL'da 59 arka plan; her iki kaynakta kayık ya da kutu benzeri nesneler 35–37 adet.

## Genelleme
Eğitim ve doğrulama arasında belirgin fark var: temiz karolarda eğitim mAP50 yaklaşık 0,97, doğrulama 0,77–0,78. Ana sorun genelleme.

## Büyük girdi boyutu (eğitmeden)
640 px girdi, 800 ve 960 px'den genel olarak daha iyi ya da eşit. Ek ölçek kazancı için 800 px ikinci geçiş yanlış alarmı artırıyor; alınmadı.
