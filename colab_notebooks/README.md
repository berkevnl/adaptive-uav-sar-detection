# Colab eğitim defteri

Eğitim Google Colab'da T4 GPU üzerinde yapılır. Yerel sonuçlar için `model_results/` kullanılır.

## `uav_training.ipynb`
YOLO26s ve YOLO26n'i aynı veri ve ayarlarla eğitir; iki modeli de aynı doğrulama alt kümelerinde ölçer; iyileştirme modüllerinin Colab'daki süresini ölçer. Eğitim sırası: önce yolo26s, sonra yolo26n; tamamlanmış bir model tekrar eğitilmez.

## Kullanım
1. Colab'da `Çalışma zamanı → Çalışma zamanı türünü değiştir → T4 GPU` seçin.
2. Google Drive'da `MyDrive/Colab Notebooks/iha_kazazede/iha_dataset.zip` dosyasının bulunduğundan emin olun (veri seti repoda yoktur).
3. İyileştirme süresi hücresi için `scripts/` klasörünü Colab'da `/content/iha/scripts` altına yükleyin.
4. Hücreleri sırayla çalıştırın. Oturum koparsa hücreleri baştan çalıştırın; eğitim kaldığı yerden devam eder.

## Çıktılar
- Drive'a yazılan: `runs/<model>/` (eğitim ve doğrulama çıktıları), `colab_metrics.csv` (alt küme metrikleri), `colab_timing.txt` (iyileştirme süresi).
- Yerel karşılıkları: `model_results/colab_reference/`.

Eğitim argümanları (`epochs=100`, `patience=20`, `mosaic=1.0`, `close_mosaic=10` vb.) yerel eğitim betiğiyle (`scripts/training/train_experiment.py`) aynıdır.
