# Colab eğitim defteri

Eğitim Google Colab'da T4 GPU üzerinde yapıldı. Yerel sonuçlar için [`model_results/`](../model_results/README.md) kullanılır.

## `uav_training.ipynb`

YOLO26s ve YOLO26n'i aynı veri ve ayarlarla eğitir, iki modeli aynı doğrulama alt kümelerinde ölçer ve iyileştirme modüllerinin Colab'daki süresini ölçer.

Eğitim sırası: önce yolo26s, sonra yolo26n. Tamamlanmış bir model tekrar eğitilmez.

## `latency_t4.ipynb`

H4 gecikme ölçümü (Colab T4, tek 640×640 giriş). Uçtan uca hattı (analiz → iyileştirme → tespit → NMS) `none`, `adaptive`, `dcp`, `clahe` için; `.pt` FP32, `.pt` FP16, TensorRT FP16 ve TensorRT FP32 ile ölçer. Ayrıca yolo26n/yolo26s model gecikmesini, tam kare (1920×1080) dilimli modu (dinamik batch'li motorla), mAP50 kaybını (hedef ≤ 1 puan) ve kaybın nedenini ayırt eden teşhis ölçümlerini (FP32 motor, batch 1, ONNX, conf 0,25'te precision/recall) verir. Son hücre (ONNX ve çalışma noktası teşhisi) ayrı eklenmiş bir hücredir.

Gerekenler: T4 GPU, Drive'da `iha_dataset.zip` ve `latency_pack.zip` (reponun `scripts/` klasörü + `weights/e0_best.pt`; Drive proje klasörüne konur ya da hücre sorunca yüklenir). yolo26s için Drive'da `runs/yolo26s/weights/best.pt` varsa o, yoksa önceden eğitilmiş `yolo26s.pt` kullanılır (gecikme için fark etmez). Çıktılar: Drive'da `latency_results.csv`, `latency_accuracy.csv`, `latency_summary.txt` ve (son hücre çalıştırılırsa) `latency_diagnosis.json`. Sonuçlar: [`docs/LATENCY.md`](../docs/LATENCY.md).

Gecikme sonuçları T4 dışı bir GPU'da alınırsa not düşülmelidir (defter ilk hücrede uyarır).

## Kullanım (`uav_training.ipynb`)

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
