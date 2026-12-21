# Özgün katkılar

> **Bu sayfa:** Projede hazır kütüphane ve yöntemlerin ötesinde bizim eklediğimiz kısımları, bunların kanıtını ve henüz yapılmamış olanları ayırarak listeler.

## Kullanılan hazır bileşenler (özgün değil)

YOLO26n / YOLOv11n / YOLOv8n (Ultralytics), YOLOX-s-lite (TI `edgeai-yolox`), Dark Channel Prior, CLAHE, Koschmieder sis modeli, HERIDAL ve SARD veri setleri. Bunlar kaynaklarıyla kullanıldı; özgünlük iddiası yoktur.

## Hazır ve ölçülmüş katkılar

| # | Katkı | Ne yaptık | Kanıt |
|---|---|---|---|
| 1 | **Bozulma üretimli eğitim verisi** | HERIDAL ve SARD karolarına sentetik sis (Koschmieder) ve düşük ışık (gama + gürültü) uyguladık; her bozulmuş karonun ham ve iyileştirilmiş çiftini ürettik. Manifest ile koşul bazlı değerlendirme yapılabiliyor | [`DATASET.md`](../scripts/data/README.md), `scripts/imgproc/degrade.py`, `scripts/data/prepare_dataset.py` |
| 2 | **Koşula duyarlı iyileştirme seçimi** | Kareyi sis / karanlık / net olarak ~1 ms'de sınıflayan, öğrenme gerektirmeyen kural: iki eşik, 5 kare histerezis, Sobel kenar enerjisi denetimi. Dengeli doğruluk %93,4 (sentetik ayarda) | [`SCRIPTS.md`](../scripts/README.md#bozulma-analizi-ve-iyileştirme-seçimi), `tests/test_degradation.py` |
| 3 | **Karo başına iyileştirme + dilimleme hattı** | Eğitimle aynı 640×640 karo düzeninde iyileştirme ve tespit; 512 adım, NMS IoU 0,3 ayarı. Tek komutla çalışır (`run.py`) | [`SCRIPTS.md`](../scripts/README.md#uçtan-uca-hat) |
| 4 | **Olumsuz sonucu da raporlayan ablasyon** | İyileştirmenin ham modeli geçmediğini ölçtük (adaptif, korumalı, füzyon); kabul kuralı (≥ 0,03 mAP50) önceden yazıldı. Bu yüzden ana sistem ham çıkarımdır | [`SCRIPTS.md`](../scripts/README.md#iyileştirme-modülleri) |
| 5 | **Değerlendirme girdisi bulgusu** | Ultralytics `val` 672 dolgulu girdi kullandığı için karo mAP50 0,706 yerine 0,742 çıkıyor; iki ölçüm yolunun sayıları birbirine karıştırılmıyor | [`SCRIPTS.md`](../scripts/README.md#değerlendirme-girdisi-boyutu-672-bulgusu) |
| 6 | **Ortak değerlendirici ve seçim yöntemi** | Dört modeli (Ultralytics ve YOLOX) aynı dilimleme ve aynı AP koduyla ölçen değerlendirici; doğrulama + test bileşik skoru, eşli bootstrap güven aralığı ve eşitlik bozucu sıra | `scripts/evaluation/compare_models.py`, [`RESULTS.md`](../results/README.md) |
| 7 | **Bağımsız, gerçek görüntülü test kümesi** | Eğitimde kullanılmayan HERIDAL ve WiSARD görüntüleri; sis sentetik, görüntüler gerçek; farklı yoğunluk düzeyleri ve insansız görüntüler | [`DATASET.md`](../scripts/data/README.md) |

## Planlanan: mimari özgünlük (henüz yapılmadı)

Nihai model seçildikten sonra denenecek; **yalnızca doğrulama ve test kümesinde kazanç gösterenler** özgün modele alınır, kazanç göstermeyenler olumsuz sonuç olarak raporlanır.

| Fikir | Gerekçe |
|---|---|
| P2 (stride 4) tespit başlığı | Küçük insanlar için ince ölçek |
| SPD-Conv ile alt örnekleme | Küçük nesnede bilgi kaybını azaltma |
| NWD / Inner-IoU kaybı | Küçük kutularda IoU'ya duyarlılığı azaltma |
| Hafif dikkat (SE/CBAM) | Düşük kontrastlı insan |
| Sis tutarlılığı yardımcı kaybı | Temiz–sisli çift üzerinde özellik tutarlılığı |
| Bilgi damıtma (büyük → n model) | Hız bütçesini koruyup doğruluğu artırma |

Her biri tek tek ve birikimli ablasyonla (APs, recall, sisli alt küme, gecikme) ölçülür. Sonuçlar bu sayfaya eklenecek.

## Sınırlar

- Katkı 2'nin eşikleri sentetik bozulmayla seçildi; gerçek sis ve gece görüntüsünde doğrulanmadı.
- Test kümesinin sisi sentetiktir; gerçek sis başarımını ölçmez.
- Tek eğitim, tek tohum: küçük farklar gürültü içinde olabilir (bu yüzden güven aralığı raporlanır).
