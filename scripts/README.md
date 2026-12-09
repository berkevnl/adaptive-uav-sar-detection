# Betikler

Betikler işlerine göre beş klasöre ayrılmıştır. Klasörler arası içe aktarma `scripts/` kökünden yapılır (`from imgproc.enhance import fast_dcp`). Her betik bu kökü `sys.path`'e kendisi ekler; ek bir `PYTHONPATH` ayarı gerekmez. Betikler proje kökünden çalıştırılır: `python scripts/<klasör>/<betik>.py`.

## Klasör yapısı

```
scripts/
  data/          Veri seti üretimi
  imgproc/       Klasik görüntü işleme çekirdeği (bozulma, analiz, iyileştirme, seçim)
  training/      Model eğitimi
  evaluation/    Doğrulama, hata analizi, çıkarım, süre ölçümü
  pipeline.py    Uçtan uca akış: analiz, seçim, iyileştirme, tespit
```

Bağımlılık yönü: `imgproc` hiçbir klasöre bağlı değildir ve veri setinden bağımsız çalışır. `data` yalnızca `imgproc`'u kullanır. `evaluation` ve `training`, `data` ve `imgproc`'u kullanabilir. `pipeline.py` en üsttedir, `imgproc` ve YOLO'yu birleştirir.

## data/ (veri seti)

| Betik | Ne yapar |
|---|---|
| `prepare_dataset.py` | HERIDAL ve SARD kaynaklarından 640×640 karo veri seti üretir; manifest, etiket ve önizleme çıktıları verir |
| `extra_data.py` | `select-wisard`: WiSARD'dan kare seçimi. `build-tiles`: Cyprus, Manipal ve WiSARD karolarını ana eğitim setinin kopyasına ekler (E4) |

## imgproc/ (klasik görüntü işleme)

| Betik | Durum | Ne yapar |
|---|---|---|
| `degrade.py` | Hazır | Sentetik sis (Koschmieder) ve düşük ışık (gama + gürültü) bozulması |
| `enhance.py` | Hazır | Fast DCP (sis) ve LAB-CLAHE (düşük ışık) iyileştirmesi |
| `analyze.py` | Hazır | Kareyi 160×120'ye küçültüp dört ölçüt çıkarır: `mean`, `std`, `dark` (karanlık kanal haritasının p5'i), `low` (parlaklığın p5'i). ~1 ms. Karar vermez, yalnızca ölçer |
| `select_enhancement.py` | Hazır | Kural tabanlı seçim (`EnhancementSelector`): Fast DCP, LAB-CLAHE veya işlem yok. Histerezis (5 ardışık kare) ve Sobel kenar enerjisi denetimi (düşerse ham kare). Eşikler dosyanın başındadır |

## training/ (eğitim)

| Betik | Ne yapar |
|---|---|
| `train_experiment.py` | Bir deneyi eğitir, tüm doğrulama alt kümelerinde ölçer ve model klasörünü (sonuç CSV'si ve README) üretir |

## evaluation/ (değerlendirme ve ölçüm)

| Betik | Durum | Ne yapar |
|---|---|---|
| `evaluate.py` | Hazır | Eğitilmiş modelleri doğrulama alt kümelerinde ölçer |
| `analyze_errors.py` | Hazır | Kaçan insanlar, yanlış alarmlar, koşul etkisi ve büyük girdi boyutu analizi |
| `tiling.py` | Hazır | Dilimleme çıkarımı. Alt komutlar: `compare` (tek geçiş ve dilimleme), `sweep` (conf × NMS IoU), `variants` (adım, TTA, 800 px), `map` (tam kare mAP50; `--holdout`) |
| `benchmark.py` | Hazır | Fast DCP ve LAB-CLAHE için süre (medyan, p95) ve kalite (PSNR, SSIM) ölçümü. T4 gecikme ölçümü de buraya eklenecek (H4) |
| `tune_thresholds.py` | Hazır | Doğrulama setinde ızgara aramayla bozulma eşiklerini seçer (`docs/thresholds.json`), tür doğruluğunu ve karışıklık matrisini raporlar |
| `robustness_sweep.py` | Hazır | Eşikleri sabit bozulma şiddetlerinde dener (`docs/robustness.csv`) |

## Testler

`python -m unittest discover -s tests -v` (proje kökünden). `tests/test_degradation.py`: analiz ölçütleri, kural, histerezis, kenar denetimi ve bozulma üretecini sınar. `tests/test_pipeline.py`: karo yerleşimini sınar. Veri setine ve model ağırlığına gerek yoktur.

Bozulma analizinin ayrıntıları: [`../docs/DEGRADATION_ANALYSIS.md`](../docs/DEGRADATION_ANALYSIS.md).

## pipeline.py (uçtan uca hat)

Tek giriş noktası: kare al → `analyze` → `select_enhancement` → seçilen iyileştirmeyi her karoya uygula → YOLO26 çıkarımı → NMS. Çıktı: tespit kutuları, seçilen yöntem ve aşama başına süre. Modlar: `tiled` (tam kare, nihai yöntem) ve `single` (tek 640 giriş, gecikme ölçümü). `--enhance adaptive|none|dcp|clahe` ile H5 ablasyonu için aynı karolar farklı hatlardan geçirilebilir. Ayrıntı: [`../docs/PIPELINE.md`](../docs/PIPELINE.md).

Örnekler:
- `python scripts/pipeline.py --weights <best.pt> --source <kare | klasör | video> --save-dir out/`
- `python scripts/data/prepare_dataset.py --help`
- `python scripts/evaluation/tiling.py map --model <best.pt> --out map_results.csv --holdout`
- `python scripts/training/train_experiment.py --data <dataset> --work <work_dir> --out model_results/<deney>/yolo26n --model yolo26n --title "..." --change "..."`

Colab'da `scripts/` klasörünün tamamı (alt klasörleriyle) `/content/iha/scripts` altına yüklenmelidir.

## Ortam değişkenleri

| Değişken | Kullanıldığı betik | Anlamı |
|---|---|---|
| `PROJECT_ROOT` | `extra_data.py`, `tiling.py` | Proje kökü (`dataset/`, `sardd.v1-aaa.yolo26/` gibi klasörlerin bulunduğu yer) |
| `WISARD_ROOT`, `CYPRUS_ROOT`, `MANIPAL_ROOT` | `extra_data.py` | Ham ek veri klasörleri |
| `HERIDAL_ROOT` | `tiling.py` | Doğrulama için HERIDAL kopyası (VOC) |
| `HERIDAL_FULL_ROOT` | `tiling.py` | Tam HERIDAL (holdout 32 kare için) |

## Veri etiketleri ve sonuç sütunları

| Etiket | Anlamı |
|---|---|
| `dosya`, `bolme`, `kaynak`, `orijinal`, `grup`, `x`, `y`, `kosul`, `kutu` | Manifest sütunları: karo adı, bölme (`train`/`val`), kaynak, orijinal görüntü, grup, karo konumu, koşul, kutu sayısı |
| `temiz`, `sis_iyi`, `karanlik_iyi`, `sis_ham`, `karanlik_ham` | Koşullar: ham, sis + Fast DCP, karanlık + LAB-CLAHE, iyileştirilmemiş sis, iyileştirilmemiş karanlık |
| `her`, `sard` | Kaynak kodları: `her` = HERIDAL, `sard` = SARD |
| `insanli`, `insansiz` | Dosya adında: insanlı / insansız karo |
| `altkume`, `goruntu`, `cikarim_ms` | Sonuç CSV'leri: alt küme, görüntü sayısı, çıkarım süresi (ms) |
