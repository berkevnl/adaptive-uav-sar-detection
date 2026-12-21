# Model karşılaştırması ve nihai model seçimi

> **Durum: TASLAK.** YOLOX-s-lite eğitimi sürüyor. Dört modelin doğrulama ve test tabloları, seçim sonucu ve yöntem notları eğitim bitince bu sayfaya `scripts/evaluation/compare_models.py report` ve `select` çıktılarıyla yazılacak.

## Plan

1. **Aynı veri, aynı ayar:** `yeni_dataset` (2750 eğitim / 550 doğrulama karosu), YOLO26n, YOLOv11n, YOLOv8n, YOLOX-s-lite.
2. **Doğrulama kümesi:** 550 karo, ortak değerlendirici (640×640 düz girdi).
3. **Test kümesi:** 50 gerçek İHA görüntüsü (HERIDAL + WiSARD, eğitimde kullanılmadı), farklı yoğunlukta sentetik sis, dilimleme çıkarımı.
4. **Seçim:** iki kümenin ortalaması × (mAP50, recall, F1) bileşik skoru; eşli bootstrap %95 aralığı; fark ayırt edilemiyorsa önce doğrulama–test tutarlılığı, sonra çıkarım süresi.

Ham çıktılar: [`results/`](README.md).

---

## Klasörler

```
comparison/    Ortak değerlendiricinin ham çıktısı: val_<model>.json, test_<model>.json, latency_<model>.json, rapor.md
training/      Model başına eğitim çıktısı: metrics.csv, README.md, egitim/ (eğriler, args.yaml, results.csv)
```

Ağırlıklar (`*.pt`) repoya girmez; yalnızca nihai model `weights/` altındadır. Eski deneyler (E0–E5): [`archive/experiments/`](../archive/experiments/README.md).
