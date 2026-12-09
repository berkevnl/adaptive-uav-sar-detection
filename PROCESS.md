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

## Hafta 3 (07.12 – 13.12.2026)

**Repo:** Betikler `data/`, `imgproc/`, `training/`, `evaluation/` klasörlerine ayrıldı.

**H2 – Bozulma analizi ve seçim:** `analyze.py` (dört ölçüt, ~1 ms), `select_enhancement.py` (kural, 5 karelik histerezis, kenar enerjisi denetimi), `tune_thresholds.py` (eşik arama) ve `robustness_sweep.py` yazıldı. Tür doğruluğu %93,4 (görülmemiş yarıda %92,2; hedef ≥ %90). Ölçütler denenerek seçildi: karanlık için parlaklığın alt %5'lik dilimi (ilk denemede %80,7), sis için karanlık kanal haritasının alt %5'lik dilimi (sis↔net %91,7 → %96,9). 15 birim test eklendi. Ayrıntılar: `docs/DEGRADATION_ANALYSIS.md`.

**H4 – Uçtan uca hat:** `pipeline.py` yazıldı: analiz ve karar tüm kare için bir kez, iyileştirme her 640×640 karoya ayrı, ardından YOLO ve NMS. `tiled` ve `single` modları, `--enhance adaptive|none|dcp|clahe` ile ablasyon modları var. Yerel denemede adaptif mod 12 kareyi (4 gerçek, 8 sentetik bozulmuş) doğru sınıfladı, video girişinde histerezis beklendiği gibi 5. karede devreye girdi. Tek karo, yerel GPU: tespit ~11 ms, iyileştirme dahil ~22 ms (T4 değeri değil). Ayrıntı: `docs/PIPELINE.md`. Seçici, analiz+karar ve iyileştirme olarak ikiye ayrıldı (`decide`, `apply_method`).

**Sınırlılıklar (rapora yazılacak):** Eşikler sentetik bozulmayla ayarlandı; gerçek sis ve gece verisiyle doğrulanmadı (hem gerçek bozulma hem insan etiketi içeren açık bir İHA seti bulunamadı). Net karelerin hataları bölgeye bağlı: HERIDAL BLA/SB bölgelerinde soluk sahneler sis, BRS bölgesinde gölgeli güneşli sahneler karanlık sanılıyor (gerçek hata, ek ölçütle ayrılamadı). Karma bozulma (sis + karanlık) kapsam dışı. İyileştirme parametreleri görüntü kalitesine göre sabitlendi, tespite göre optimize edilmedi.

## Sonraki adımlar
1. Gecikmenin T4'te ölçülmesi (`pipeline.py --mode single`), TensorRT FP16 ve n/s karşılaştırması (H4).
2. Cyprus kırsal holdout için tam kare test seti (H3).
3. H5 ablasyonu: aynı karolar ham, hep-DCP, hep-CLAHE ve adaptif olarak (eşleştirilmiş ölçüm). İyileştirmenin tespite katkısı burada ölçülecek.
4. Kendi 100 görüntülük test seti (yetişmezse ertelenebilir). Gerçek gece/sis karesi için `WiSARDv1` ve RGBTDronePerson gibi kaynaklar değerlendirilebilir.
