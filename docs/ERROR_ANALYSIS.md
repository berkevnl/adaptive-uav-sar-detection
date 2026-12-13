# Hata analizi

> **Bu sayfa:** Modelin hangi insanları kaçırdığını, hangi durumlarda yanlış alarm verdiğini ve genelleme sorununu anlatır.

## Kısaca

- Küçük insanlar (0–24 px) en çok kaçırılan grup.
- Karanlık ve iyileştirilmemiş görüntülerde recall düşük.
- Ana sorun genelleme: eğitimde mAP50 ~0,97, doğrulamada ~0,77.

---

Doğrulama kümesinde (673 insan) conf 0,25 ve IoU 0,5 ile yapılan ölçüm. Ayrıntılı tablolar analiz çıktılarında; burada özet var.

---

## Kaçan insanlar

| Model | Toplam recall | Recall (conf 0,05) | İnsansız karoda alarm |
|---|---|---|---|
| yolo26s | 0,695 | 0,808 | 11 / 55 |
| **yolo26n** | 0,672 | 0,785 | 7 / 55 |

**Boyut:** En çok kaçan grup küçük insanlar (0–24 px, HERIDAL). yolo26n'de bu grupta recall 0,545; conf 0,05'te 0,818. SARD'da 24–32 px aralığı da zayıf (0,250).

**Koşul:** En düşük recall karanlık ve iyileştirilmemiş görüntülerde. yolo26n için:
- SARD karanlık-ham: 0,576; karanlık-iyileştirilmiş: 0,588
- HERIDAL karanlık-ham: 0,476

**Kaynak:** SARD'ın 892–1129 kare bloğu (0,643) ve 1264–1336 bloğu (0,346) zayıf. HERIDAL'da BRS grubu (0,400) zayıf.

## Yanlış alarmlar (yolo26n)

En sık yanlış alarm arka plan öğelerinden geliyor: SARD'da 64, HERIDAL'da 59 arka plan. İki kaynakta da kayık ya da kutu benzeri nesneler 35–37 adet.

## Genelleme

Eğitim ve doğrulama arasında belirgin fark var. Temiz karolarda eğitim mAP50 yaklaşık 0,97, doğrulama 0,77–0,78. **Ana sorun genellemedir.**

## Girdi boyutu (eğitim yapmadan)

640 px girdi, 800 ve 960 px'e göre genel olarak daha iyi ya da eşit. 800 px ikinci geçiş ek kazanç sağlamadı ve yanlış alarmı artırdığı için alınmadı.
