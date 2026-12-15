# Betikler

Ana süreç betikleri dört klasörde toplanır. Uçtan uca hat `pipeline.py` bunların üstündedir. Deney ve yardımcı betikler [`archive/scripts/`](../archive/scripts/) altındadır.

Betikler proje kökünden çalıştırılır: `python scripts/<klasör>/<betik>.py`. Klasörler arası içe aktarma `scripts/` kökünden yapılır (`from imgproc.enhance import fast_dcp`); her betik bu kökü kendisi ekler, `PYTHONPATH` gerekmez.

---

## Yapı

```
scripts/
  data/          Veri seti üretimi
  imgproc/       Klasik görüntü işleme: bozulma, analiz, iyileştirme, seçim
  training/      Model eğitimi
  evaluation/    Doğrulama, hata analizi, dilimleme çıkarımı, eşik araması
  pipeline.py    Uçtan uca hat: analiz, seçim, iyileştirme, tespit
```

**Bağımlılık yönü:** `imgproc` hiçbir klasöre bağlı değildir. `data` yalnızca `imgproc`'u kullanır. `evaluation` ve `training`, `data` ile `imgproc`'u kullanabilir. `pipeline.py` en üsttedir ve `imgproc` ile YOLO'yu birleştirir.

---

## data/

| Betik | Görev |
|---|---|
| `prepare_dataset.py` | HERIDAL ve SARD kaynaklarından 640×640 karo veri seti üretir; manifest, etiket ve önizleme çıktıları verir |

## imgproc/

| Betik | Görev |
|---|---|
| `degrade.py` | Sentetik sis (Koschmieder) ve düşük ışık (gama + gürültü) bozulması |
| `enhance.py` | Fast DCP (sis) ve LAB-CLAHE (düşük ışık) iyileştirmesi |
| `analyze.py` | Kareyi 160×120'ye küçültüp dört ölçüt çıkarır: `mean`, `std`, `dark` (karanlık kanal haritasının p5'i), `low` (parlaklığın p5'i). ~1 ms. Karar vermez, yalnızca ölçer |
| `select_enhancement.py` | Kural tabanlı seçim (`EnhancementSelector`): Fast DCP, LAB-CLAHE ya da işlem yok. Histerezis (5 ardışık kare) ve Sobel kenar enerjisi denetimi (düşerse ham kare). Eşikler dosyanın başında |

## training/

| Betik | Görev |
|---|---|
| `train_experiment.py` | Bir deneyi eğitir, doğrulama alt kümelerinde ölçer ve model klasörünü (sonuç CSV'si ve README) üretir |

## evaluation/

| Betik | Görev |
|---|---|
| `evaluate.py` | Eğitilmiş modelleri doğrulama alt kümelerinde ölçer |
| `ap50_predict_path.py` | Karo düzeyi AP50'yi `predict` yolundan hesaplar; girdi boyutu `--pad` ile belirlenir. `.pt`, ONNX ve TensorRT'yi aynı girdide karşılaştırmak için kullanıldı (`docs/LATENCY.md`) |
| `analyze_errors.py` | Kaçan insanlar, yanlış alarmlar, koşul etkisi ve girdi boyutu analizi. `train_experiment.py` tarafından kullanılır |
| `tiling.py` | Dilimleme çıkarımı. Alt komutlar: `compare` (tek geçiş ve dilimleme), `sweep` (conf × NMS IoU), `variants` (adım, TTA, 800 px), `map` (tam kare mAP50; `--holdout`) |
| `tune_thresholds.py` | Doğrulama setinde ızgara aramayla bozulma eşiklerini seçer (`docs/thresholds.json`); tür doğruluğunu ve karışıklık matrisini raporlar. `select_enhancement.py` ve testler bu kuralı kullanır |

## pipeline.py

Tek giriş noktası: kare → `analyze` → `select_enhancement` → seçilen iyileştirme (her karoya ayrı) → YOLO26 → NMS. Çıktı: tespit kutuları, seçilen yöntem ve aşama başına süre.

- **Modlar:** `tiled` (tam kare, ana yöntem) ve `single` (tek 640 giriş, gecikme ölçümü)
- **`--enhance`:** `none` (varsayılan, ana sistem), `adaptive`, `dcp`, `clahe`
- Ayrıntı: [`../docs/PIPELINE.md`](../docs/PIPELINE.md)

**Örnekler:**

```bash
python run.py <kaynak>                                                     # tek komut (önerilen)
python scripts/pipeline.py --weights <best.pt> --source <kaynak> --save-dir out/
python scripts/data/prepare_dataset.py --help
python scripts/evaluation/tiling.py map --model <best.pt> --out map_results.csv --holdout
python scripts/training/train_experiment.py --data <dataset> --work <work_dir> --out model_results/<deney>/yolo26n --model yolo26n --title "..." --change "..."
```

Colab'da `scripts/` klasörünün tamamı (alt klasörleriyle) `/content/iha/scripts` altına yüklenmelidir.

---

## Testler

```bash
python -m unittest discover -s tests -v
```

- `tests/test_degradation.py`: analiz ölçütleri, kural, histerezis, kenar denetimi ve bozulma üreteci
- `tests/test_pipeline.py`: karo yerleşimi

Veri setine ve model ağırlığına gerek yoktur. Bozulma analizinin ayrıntıları: [`../docs/DEGRADATION_ANALYSIS.md`](../docs/DEGRADATION_ANALYSIS.md).

---

## Ortam değişkenleri

| Değişken | Kullanıldığı yer | Anlamı |
|---|---|---|
| `PROJECT_ROOT` | `tiling.py`; `tune_thresholds.py` için `--data` varsayılanı (`$PROJECT_ROOT/dataset`) | Proje kökü: `dataset/`, `sardd.v1-aaa.yolo26/` gibi klasörlerin bulunduğu yer |
| `HERIDAL_ROOT` | `tiling.py` | Doğrulama için HERIDAL kopyası (VOC) |
| `HERIDAL_FULL_ROOT` | `tiling.py` | Tam HERIDAL (32 kareli holdout için) |

---

## Sonuç ve veri sütunları

| Sütun | Anlamı |
|---|---|
| `dosya`, `bolme`, `kaynak`, `orijinal`, `grup`, `x`, `y`, `kosul`, `kutu` | Manifest: karo adı, bölme (`train`/`val`), kaynak, orijinal görüntü, grup, karo konumu, koşul, kutu sayısı |
| `temiz`, `sis_iyi`, `karanlik_iyi`, `sis_ham`, `karanlik_ham` | Koşullar: ham, sis + Fast DCP, karanlık + LAB-CLAHE, iyileştirilmemiş sis, iyileştirilmemiş karanlık |
| `her`, `sard` | Kaynak: `her` = HERIDAL, `sard` = SARD |
| `insanli`, `insansiz` | Dosya adında: insanlı ya da insansız karo |
| `altkume`, `goruntu`, `cikarim_ms` | Sonuç CSV'leri: alt küme, görüntü sayısı, çıkarım süresi (ms) |
| `tur`, `seviye`, `egitim_araliginda`, `dogru_oran` | `docs/robustness.csv`: bozulma türü (`net`, `sis`, `karanlik`), şiddet (`t=…` ya da `gama=…`), eğitim aralığında olup olmadığı, doğru sınıflanan oran |
| `kare`, `x1`, `y1`, `x2`, `y2`, `skor` | `pipeline.py --csv` çıktısı: kare adı, kutu (xyxy, kare koordinatı), güven skoru |

---

## Arşiv

Ana süreç dışındaki betikler `archive/scripts/` altındadır. Ana akışa bağlı değildirler; yollarını `scripts/` kökünden bulurlar.

| Betik | Görev |
|---|---|
| `archive/scripts/evaluation/benchmark.py` | Fast DCP ve LAB-CLAHE süre/kalite ölçümü (`enhance.py` parametreleri bu ölçümle seçildi) |
| `archive/scripts/evaluation/robustness_sweep.py` | Eşikleri sabit bozulma şiddetlerinde dener |
| `archive/scripts/evaluation/ablation.py` | İyileştirme yöntemlerinin ablasyonu (korumalı mod, füzyon dahil) |
| `archive/scripts/evaluation/run_test_set.py` | Etiketli test kümesini dört yöntemle çalıştırır ve önyüklemeli farkları hesaplar |
| `archive/scripts/data/extra_data.py` | E4 için WiSARD, Cyprus, Manipal verisi (ortam değişkenleri: `WISARD_ROOT`, `CYPRUS_ROOT`, `MANIPAL_ROOT`) |
| `archive/scripts/data/build_clean_dataset.py`, `add_wisard_clean.py` | E5 için temiz veri seti |

Bu betikler deney tekrarı içindir; bağımlılık ve yollar eski düzenden kalabilir.
