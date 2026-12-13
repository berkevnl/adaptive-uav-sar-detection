# Colab eğitim defteri

Eğitim Google Colab'da T4 GPU üzerinde yapıldı. Yerel sonuçlar için [`model_results/`](../model_results/README.md) kullanılır.

## `uav_training.ipynb`

YOLO26s ve YOLO26n'i aynı veri ve ayarlarla eğitir, iki modeli aynı doğrulama alt kümelerinde ölçer ve iyileştirme modüllerinin Colab'daki süresini ölçer.

Eğitim sırası: önce yolo26s, sonra yolo26n. Tamamlanmış bir model tekrar eğitilmez.

## Kullanım

1. Colab'da **Çalışma zamanı → Çalışma zamanı türünü değiştir → T4 GPU** seçin.
2. Google Drive'da `MyDrive/Colab Notebooks/iha_kazazede/iha_dataset.zip` dosyasının bulunduğundan emin olun. Veri seti repoda yoktur.
3. İyileştirme süresi hücresi için `scripts/` klasörünü Colab'da `/content/iha/scripts` altına yükleyin.
4. Hücreleri sırayla çalıştırın. Oturum koparsa hücreleri baştan çalıştırın; eğitim kaldığı yerden devam eder.

## Çıktılar

| Çıktı | Konum |
|---|---|
| Eğitim ve doğrulama | Drive: `runs/<model>/` |
| Alt küme metrikleri | Drive: `colab_metrics.csv` |
| İyileştirme süresi | Drive: `colab_timing.txt` |
| Yerel karşılıkları | `archive/experiments/colab_reference/` |

Eğitim argümanları (`epochs=100`, `patience=20`, `mosaic=1.0`, `close_mosaic=10` vb.) yerel eğitim betiğiyle ([`scripts/training/train_experiment.py`](../scripts/training/train_experiment.py)) aynıdır.
