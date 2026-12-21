# Sonuçlar

Model karşılaştırmasının ham çıktıları. Yorumlanmış tablolar ve nihai model seçimi: [`docs/RESULTS.md`](../docs/RESULTS.md).

```
comparison/    Ortak değerlendiricinin ham çıktısı: val_<model>.json, test_<model>.json (kare başına skorlar)
training/      Model başına eğitim çıktısı: metrics.csv, README.md, egitim/ (eğriler, args.yaml, results.csv)
T4_gecikme/    Colab T4 gecikme ve TensorRT ham çıktıları (E0 ağırlığı)
```

Ağırlıklar (`*.pt`) repoya girmez; yalnızca nihai model `weights/` altındadır. Eski deneyler (E0–E5): [`archive/experiments/`](../archive/experiments/README.md).
