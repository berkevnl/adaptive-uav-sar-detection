# Betikler

Yol bilgisi ortam değişkenlerinden okunur; tanımlı değilse çalışma dizini kullanılır. Betikler aynı klasörde olduğu için birbirini doğrudan içe aktarır; ek bir PYTHONPATH ayarı gerekmez.

| Betik | Ne yapar |
|---|---|
| `prepare_dataset.py` | HERIDAL ve SARD kaynaklarından 640×640 karo veri seti üretir; manifest, etiket ve önizleme çıktıları verir |
| `degrade.py` | Sentetik sis (Koschmieder) ve düşük ışık (gama + gürültü) bozulması |
| `enhance.py` | Fast DCP (sis) ve LAB-CLAHE (düşük ışık) iyileştirmesi |
| `extra_data.py` | `select-wisard`: WiSARD'dan kare seçimi. `build-tiles`: Cyprus, Manipal ve WiSARD karolarını ana eğitim setinin kopyasına ekler (E4) |
| `train_experiment.py` | Bir deneyi eğitir, tüm doğrulama alt kümelerinde ölçer ve model klasörünü (sonuç CSV'si ve README) üretir |
| `evaluate.py` | Eğitilmiş modelleri doğrulama alt kümelerinde ölçer |
| `analyze_errors.py` | Kaçan insanlar, yanlış alarmlar, koşul etkisi ve büyük girdi boyutu analizi |
| `benchmark.py` | Fast DCP ve LAB-CLAHE için süre (medyan, p95) ve kalite (PSNR, SSIM) ölçümü |
| `tiling.py` | Dilimleme çıkarımı. Alt komutlar: `compare` (tek geçiş ve dilimleme), `sweep` (conf × NMS IoU), `variants` (adım, TTA, 800 px), `map` (tam kare mAP50; `--holdout`) |

Örnek: `python scripts/tiling.py map --model <best.pt> --out map_results.csv --holdout`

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
