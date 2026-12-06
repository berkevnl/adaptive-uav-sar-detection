# Süreç: haftalık ilerleme

Öneri hedefleri (H1–H6) ve planlanan haftalar proje klasöründeki `proje_onerisi.pdf` içindedir. Burada yalnızca yapılanlar yazılır.

## Hafta 1 (23.11.2026)

- Proje öneri formu hazırlandı ve teslim edildi (`proje_onerisi.pdf`).

## Hafta 2 (30.11 – 06.12.2026)

**H1 – Veri seti:** HERIDAL ve SARD sızıntıları giderildi. 3.300 karo (640×640) üretildi. Etiketler kontrol edildi. HERIDAL'da 561 etiketsiz eğitim görüntüsü dışlandı; 101 test görüntüsünün 65'i eğitim kopyası çıktığı için kaldırıldı. SARD doğrulaması ardışık kare bloğu olarak ayrıldı.

**H2 – İyileştirme modülleri:** Fast DCP ve LAB-CLAHE parametreleri sabitlendi. Süre ve kalite ölçüldü (yerel CPU, medyan ~8 ms ve ~3 ms). Sis PSNR 13,2 → 22,5 dB. Bozulma analizi ve eşik araması yapılmadı.

**H3 – Eğitim:** yolo26s ve yolo26n Colab T4'te eğitildi (genel mAP50 0,719 ve 0,732). Yerel E0 temel modeli 0,743 ile Colab sonucuyla uyumlu. Düzeltme denemeleri E0'ı geçemedi: E1a flipud (0,693), E2a cls (0,697), E0_mosaic (0,710).

**E4 (ek veri):** E0'a Cyprus, Manipal ve WiSARD karoları eklendi. En iyi doğrulama mAP50 0,720 (E0 0,743). Karar kuralı sağlanmadığı için alınmadı.

**H4 – Çıkarım:** Tam karede tek geçiş recall'u 0,31. 640 karo ve %20 bindirme ile 0,76. NMS IoU 0,3 ve conf 0,25 nihai ayar. Adım 448, TTA ve 800 px ek kazanç sağlamadı.

**Ölçüm (doğrulama, 465 kare):** mAP50 0,671, recall 0,762, precision 0,493.

**Repo:** Klasörler düzleştirildi, betik ve dokümanlar yeniden düzenlendi, sonuçlar `model_results/` altında tek README'de toplandı. Eğitilmiş ağırlıklar yerel olarak tutulur, git'e girmez.

## Sonraki adımlar (Hafta 3)

1. H2: 160×120 bozulma analizi, eşik araması (hedef doğruluk ≥ %90, histerezis ≥ 5 kare).
2. Cyprus kırsal holdout için tam kare test seti.
3. Kural tabanlı iyileştirme seçimi kodu ve birim testleri.
4. H5: kendi 100 görüntülük test setinin derlenmesi ve etiketlenmesi. (Yetişmeme durumunda sonraki haftalarda değerlendirilebilir.)
5. H4: gecikmenin T4'te ölçülmesi.
