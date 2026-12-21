# Betikler

> Projenin tüm betikleri ve çalışma hattı. Betikler proje kökünden çalıştırılır: `python scripts/<klasör>/<betik>.py`. Her betik `scripts/` kökünü kendisi ekler, `PYTHONPATH` gerekmez.

```
scripts/
  data/          Veri seti üretimi (ve veri seti belgesi)
  imgproc/       Görüntü işleme: sentetik sis, sis ölçümü, sis giderme
  training/      Model eğitimi (Ultralytics ve YOLOX)
  evaluation/    Model karşılaştırma, doğrulama, dilimleme çıkarımı, eşik araması
  pipeline.py    Uçtan uca hat: ölçüm, (isteğe bağlı) iyileştirme, tespit
  hud.py         Çıktı görüntüsüne etiket (HUD) ve kutu çizimi
```

> [!NOTE]
> **Bağımlılık yönü:** `imgproc` hiçbir klasöre bağlı değildir. `data` yalnızca `imgproc`'u kullanır. `evaluation` ve `training`, `data` ile `imgproc`'u kullanabilir. `pipeline.py` en üsttedir.

---

## Betikler

### `data/`

| Betik | Görev |
|---|---|
| `prepare_dataset.py` | HERIDAL ve SARD'dan 640×640 karo veri seti üretir; manifest, etiket ve önizleme verir. Ayrıntı: [`data/README.md`](data/README.md) |

### `imgproc/`

| Betik | Görev |
|---|---|
| `degrade.py` | Sentetik sis üretimi (Koschmieder: `I = J·t + A·(1−t)`) |
| `analyze.py` | Kareyi 160×120'ye küçültüp sis ölçütlerini çıkarır (~1 ms). Karar vermez, yalnızca ölçer |
| `select_enhancement.py` | Sisli mi, net mi? İki eşikli kural, histerezis ve kenar denetimi |
| `enhance.py` | Fast DCP ile sis giderme |

### `training/`

| Betik | Görev |
|---|---|
| `train_experiment.py` | Bir Ultralytics modelini eğitir, doğrulama alt kümelerinde ölçer, model klasörünü (CSV + README) üretir |
| `yolox_exp.py` | YOLOX-s-lite deney tanımı (aynı veri ve bölme). Veri ve çıktı yolu `YOLOX_VERI`, `YOLOX_CIKTI` ortam değişkenleriyle verilir |

### `evaluation/`

| Betik | Görev |
|---|---|
| `compare_models.py` | **Dört modeli tek ortak değerlendiriciyle karşılaştırır.** Alt komutlar: `run`, `latency`, `report`, `select` |
| `side_by_side.py` | Ham ve iyileştirilmiş girdi üzerindeki çıkarımı tek görüntüde yan yana çizer |
| `evaluate.py` | Eğitilmiş modelleri doğrulama alt kümelerinde ölçer |
| `analyze_errors.py` | Kaçan insanlar, yanlış alarmlar, girdi boyutu analizi |
| `tiling.py` | Dilimleme çıkarımı ve eşik taramaları (`compare`, `sweep`, `variants`, `map`) |
| `tune_thresholds.py` | Sis eşiğini doğrulama setinde ızgara aramayla seçer (`thresholds.json`) |
| `ap50_predict_path.py` | Karo AP50'yi `predict` yolundan hesaplar; girdi boyutu `--pad` ile ayarlanır |

---

## Çalışma hattı

```
Görüntü → Sis ölçümü → (isteğe bağlı) sis giderme → Parçalara bölme → Tespit → Birleştirme → Çıktı
```

| Adım | Ne olur |
|---|---|
| **Sis ölçümü** | Kare için bir kez, 160×120 çözünürlükte. Karanlık kanal ölçütü (`dark`) eşiği geçerse "sisli" |
| **Sis giderme** | Yalnızca `--enhance adaptive` ya da `dcp` ile. Her 640×640 parçaya ayrı uygulanır. **Varsayılan: kapalı** |
| **Parçalara bölme** | 640×640, adım 512 (%20 bindirme). Küçük insanlar kaybolmaz, sınırdaki kişi kaçmaz |
| **Tespit** | Parçalar 16'lık gruplarla modele verilir, kutular kare koordinatına taşınır |
| **Birleştirme** | Parçalar arası NMS (IoU 0,3), güven eşiği 0,25 |

```bash
python run.py <kaynak>                         # önerilen: görüntü, klasör ya da video
python scripts/pipeline.py --weights <w.pt> --source <kaynak> [--enhance none|adaptive|dcp] [--save-dir out/] [--csv det.csv]
```

```python
from pipeline import Pipeline
pipe = Pipeline("weights/yolo26n_final.pt", mode="tiled")     # enhance="none" varsayılan
boxes, scores, info = pipe.process(frame)                     # frame: BGR uint8
```

`info`: sınıf kararı, uygulanan yöntem (yöntem → parça sayısı), aşama süreleri (`analysis_ms`, `enhance_ms`, `detect_ms`, `nms_ms`, `total_ms`).

> [!TIP]
> **Neden her parçaya ayrı sis giderme?** Model, sisin ve gidermenin 640×640 parça başına uygulandığı veriyle eğitildi. Atmosfer ışığı kestirimi de parça başına yapılır. Bu yüzden parça sınırlarında renk farkı görülebilir (`side_by_side.py` çıktısında).

---

## Sis ölçümü ve giderme

**Ölçüm (`analyze.py`, `select_enhancement.py`):**

| | Değer |
|---|---|
| Ölçüt `dark` | Karanlık kanal haritasının alt %5 dilimi. Sis her yere taban seviyesi eklediği için yükselir |
| Kural | `dark ≥ 0,21` → sisli, değilse net |
| Histerezis | Video için 5 ardışık kare, görüntü için 1 |
| Kenar denetimi | Giderme kenar enerjisini artırmazsa ham kare kullanılır |
| Doğruluk | %93,4 (sentetik sisle seçilen eşikler; gerçek sis verisinde doğrulanmadı) |

**Sis düzeyi (yalnızca HUD'da gösterilir, kararı etkilemez):** `dark` ile sentetik sis kalınlığı `t` arasındaki korelasyon −0,94. `dark < 0,40` hafif, `< 0,53` orta, üstü yoğun. Eşikler doğrulama setindeki `t` aralıklarından alındı; test kümesindeki gruplarla örtüştü.

**Giderme (`enhance.py`):** Fast DCP, `patch=15, omega=0,85, t0=0,1`. Parametreler görüntü kalitesine (PSNR/SSIM) göre seçildi, tespit başarımına göre optimize edilmedi.

> [!WARNING]
> **Sis gidermenin tespite katkısı kanıtlanmadı.** Önceki deneyde (eski veri seti, E0 modeli) hiçbir giderme yöntemi ham modeli geçemedi; bu yüzden varsayılan kapalıdır. Bu ablasyon nihai model ve yeni veriyle yeniden yapılmadı. Ayrıntılı eski sayılar: [`archive/docs/SURECLER_E0_AYRINTI.md`](../archive/docs/SURECLER_E0_AYRINTI.md).

---

## Model karşılaştırması

```bash
# Her model ve her küme için bir kez (YOLOX, edgeai-yolox ortamıyla çalıştırılır)
python scripts/evaluation/compare_models.py run     --name yolo26n --kind ultra --weights <best.pt> --set val  --data <yeni_dataset> --out results/comparison
python scripts/evaluation/compare_models.py run     --name yolo26n --kind ultra --weights <best.pt> --set test --data <test-seti>    --out results/comparison
python scripts/evaluation/compare_models.py latency --name yolo26n --kind ultra --weights <best.pt> --data <test-seti> --out results/comparison --device 0

python scripts/evaluation/compare_models.py report --dir results/comparison --out results/comparison/rapor.md
python scripts/evaluation/compare_models.py select --dir results/comparison --out results/comparison/secim.md
```

| Alt komut | Çıktı |
|---|---|
| `run` | `val_<model>.json`, `test_<model>.json`: kare başına skorlar ve eşleşme bayrakları |
| `latency` | `latency_<model>.json`: tek 640×640 karede medyan ve p95 süre |
| `report` | Doğrulama ve test tabloları, alt kümeler, bootstrap güven aralıkları |
| `select` | Bileşik skor, eşli bootstrap, eşitlik bozucu sıra, seçilen model |

Sonuçlar ve yorum: [`results/README.md`](../results/README.md).

---

## Yardımcı bilgiler

| Ortam değişkeni | Kullanıldığı yer | Anlamı |
|---|---|---|
| `PROJECT_ROOT` | `tiling.py`, `tune_thresholds.py` | Veri klasörlerinin bulunduğu kök |
| `HERIDAL_ROOT`, `HERIDAL_FULL_ROOT` | `tiling.py` | HERIDAL kopyaları |
| `YOLOX_VERI`, `YOLOX_CIKTI` | `yolox_exp.py` | YOLOX veri ve çıktı klasörü |

**Testler:** `python -m unittest discover -s tests` (19 test: bozulma, seçim kuralı, sis düzeyi, parça yerleşimi).

**Arşiv:** Ana süreç dışı betikler [`archive/scripts/`](../archive/scripts/) altındadır (ablasyon, süre ölçümü, eski veri hazırlığı). Eski düzene göre yazıldıkları için çalışmaları garanti değildir. Kodda kalan LAB-CLAHE (karanlık iyileştirmesi) eski deneylerden kalmadır; proje yalnızca sisi ele alır.
