# Betikler

> Projenin tüm betikleri ve çalışma hattı. Betikler proje kökünden çalıştırılır: `python scripts/<klasör>/<betik>.py`. Her betik `scripts/` kökünü kendisi ekler, `PYTHONPATH` gerekmez.

```
scripts/
  data/          Veri seti üretimi
  imgproc/       Görüntü işleme: sentetik sis, sis ölçümü, sis giderme, çıktı etiketi
  training/      Model eğitimi, Ultralytics ve YOLOX
  evaluation/    Model karşılaştırma, yan yana gösterim, eşik araması
  pipeline.py    Uçtan uca hat: ölçüm, isteğe bağlı iyileştirme, tespit
```

> [!NOTE]
> **Bağımlılık yönü:** `imgproc` hiçbir klasöre bağlı değildir. `data` yalnızca `imgproc`'u kullanır. `evaluation` ve `training`, `data` ile `imgproc`'u kullanabilir. `pipeline.py` en üsttedir.

---

## Betikler

### `data/`

| Betik | Görev |
|---|---|
| `prepare_dataset.py` | HERIDAL ve SARD'dan 640×640 karo veri seti üretir: temiz, sis ham, sis giderilmiş. Manifest, etiket ve önizleme verir. Ayrıntı: [`data/README.md`](data/README.md) |
| `make_fog_variant.py` | Test kümesinin sisli görüntülerini eğitimdekinden farklı bir sisle yeniden üretir. Ayrıntı: [`data/README.md`](data/README.md#farklı-sisli-test-kümesi) |
| `make_sample_sheet.py` | Veri setinden temiz ve üç sis düzeyi için örnek tabaka üretir, `ornek_sis.jpg`. Model tespitleri ve HUD ile çizer |

### `imgproc/`

| Betik | Görev |
|---|---|
| `degrade.py` | Sentetik sis üretimi: `I = J·t + A·(1−t)`. `add_haze` eğitim verisi, `add_varied_haze` farklı sisli test kümesi için |
| `analyze.py` | Kareyi 160×120'ye küçültüp sis ölçütlerini çıkarır, yaklaşık 1 ms. Karar vermez, yalnızca ölçer |
| `select_enhancement.py` | Sisli mi, net mi? Tek eşikli kural, histerezis ve kenar denetimi |
| `enhance.py` | Fast DCP ile sis giderme |
| `hud.py` | Çıktı görüntüsüne kutuları ve etiketi çizer: görüntü türü, sis düzeyi, insan sayısı, iyileştirme durumu |

### `training/`

| Betik | Görev |
|---|---|
| `train_experiment.py` | Bir Ultralytics modelini eğitir, doğrulama alt kümelerinde ölçer, model klasörünü üretir |
| `yolox_exp.py` | YOLOX-s-lite deney tanımı, aynı veri ve bölme. Veri ve çıktı yolu `YOLOX_VERI`, `YOLOX_CIKTI` ortam değişkenleriyle verilir |

### `evaluation/`

| Betik | Görev |
|---|---|
| `compare_models.py` | Dört modeli tek ortak değerlendiriciyle karşılaştırır. Alt komutlar: `run`, `latency`, `report`, `select`, `threshold` |
| `external_models.py` | Nihai modeli (AeroHumaze) ve yayımlanmış hazır modelleri üç ölçekte ölçer. Sonuç: [`results/external/README.md`](../results/external/README.md) |
| `external_charts.py` | Hazır model karşılaştırmasının özet sayılarını, güven aralıklarını ve grafiklerini üretir |
| `scale_pass.py` | Küçültülmüş ek geçiş deneyi: büyük görünen insanlar için kareyi küçültüp ikinci kez taramak. Sonuç: [`results/comparison/olcek_gecis.md`](../results/comparison/olcek_gecis.md) |
| `size_recall.py` | Kutu boyutuna göre recall: model hangi boyutta insanları kaçırıyor. Sonuç: [`results/comparison/boyut_recall.md`](../results/comparison/boyut_recall.md) |
| `adaptive_dcp.py` | Sis düzeyine göre ayarlanan Fast DCP deneyi: ham, sabit ve uyarlanan karşılaştırması. Sonuç: [`results/comparison/adaptive_dcp.md`](../results/comparison/adaptive_dcp.md) |
| `side_by_side.py` | Ham ve iyileştirilmiş girdi üzerindeki çıkarımı tek görüntüde yan yana çizer |
| `tune_thresholds.py` | Sis eşiğini doğrulama setinde ızgara aramayla seçer, `thresholds.json` |
| `ap50_predict_path.py` | Karo AP50'yi `predict` yolundan hesaplar; girdi boyutu `--pad` ile ayarlanır |

---

## Çalışma hattı

```
Görüntü → Sis ölçümü → isteğe bağlı sis giderme → Parçalara bölme → Tespit → Birleştirme → Çıktı
```

| Adım | Ne olur |
|---|---|
| Sis ölçümü | Kare için bir kez, 160×120 çözünürlükte. `dark` ölçütü eşiği geçerse "sisli" |
| Sis giderme | Yalnızca `--enhance adaptive` ya da `dcp` ile. Her 640×640 parçaya ayrı uygulanır. Varsayılan: kapalı |
| Parçalara bölme | 640×640, adım 512, %20 bindirme. Küçük insanlar kaybolmaz, sınırdaki kişi kaçmaz |
| Tespit | Parçalar 16'lık gruplarla modele verilir, kutular kare koordinatına taşınır |
| Birleştirme | Parçalar arası NMS, IoU 0,3. Güven eşiği 0,25 |

```bash
python run.py <kaynak>                         # önerilen: görüntü, klasör ya da video
python scripts/pipeline.py --weights <w.pt> --source <kaynak> [--enhance none|adaptive|dcp] [--save-dir out/] [--csv det.csv]
```

```python
from pipeline import Pipeline
pipe = Pipeline("results/training/yolo26n/weights/yolo26n_final.pt", mode="tiled")     # enhance="none" varsayılan
boxes, scores, info = pipe.process(frame)                     # frame: BGR uint8
```

`info`: sınıf kararı, uygulanan yöntem ve parça sayısı, aşama süreleri.

> [!TIP]
> **Neden her parçaya ayrı sis giderme?** Model, sisin ve gidermenin 640×640 parça başına uygulandığı veriyle eğitildi. Atmosfer ışığı kestirimi de parça başına yapılır. Bu yüzden parça sınırlarında renk farkı görülebilir.

---

## Sis ölçümü ve giderme

Ölçüm:

| | Değer |
|---|---|
| Ölçüt `dark` | Karanlık kanal haritasının alt %5 dilimi. Sis her yere taban seviyesi eklediği için yükselir |
| Kural | `dark ≥ 0,21` → sisli, değilse net |
| Histerezis | Video için 5 ardışık kare, görüntü için 1 |
| Kenar denetimi | Giderme kenar enerjisini artırmazsa ham kare kullanılır |
| Doğruluk | %96,7, temiz ve sentetik sisli doğrulama karoları. Eşik sentetik sisle seçildi, gerçek sis verisinde doğrulanmadı |

Sis düzeyi (yalnızca HUD'da gösterilir, kararı etkilemez): `dark` ile sentetik sis kalınlığı `t` arasındaki korelasyon −0,94. `dark < 0,40` hafif, `< 0,53` orta, üstü yoğun. Eşikler doğrulama setindeki `t` aralıklarından alındı; test kümesindeki gruplarla örtüştü.

Giderme: Fast DCP, `patch=15, omega=0,85, t0=0,1`. Parametreler görüntü kalitesine göre seçildi, tespit başarımına göre optimize edilmedi.

> [!WARNING]
> **Sis gidermenin tespite katkısı kanıtlanmadı.** Nihai modelde ve test kümesinde sabit DCP hamdan 0,069, sis düzeyine göre ayarlanan DCP 0,024 mAP50 geride kaldı; bu yüzden varsayılan kapalıdır. Eski E0 deneyi de aynı yöndeydi. Gelişme güven eşiği ayarında aranır, bkz. [`results/README.md`](../results/README.md#sis-giderme-ve-güven-eşiği). Ayrıntılı eski sayılar: [`archive/docs/SURECLER_E0_AYRINTI.md`](../archive/docs/SURECLER_E0_AYRINTI.md).

---

## Model karşılaştırması

```bash
# Her model ve her küme için bir kez. YOLOX, edgeai-yolox ortamıyla çalışır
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
| `threshold` | Güven eşiği taraması: doğrulama ve test için recall, precision, F1, yanlış alarm |
| `select` | Bileşik skor, eşli bootstrap, eşitlik bozucu sıra, seçilen model |

Sonuçlar ve yorum: [`results/README.md`](../results/README.md).

---

## Yardımcı bilgiler

| Ortam değişkeni | Kullanıldığı yer | Anlamı |
|---|---|---|
| `YOLOX_VERI`, `YOLOX_CIKTI` | `yolox_exp.py` | YOLOX veri ve çıktı klasörü |

Testler: `python -m unittest discover -s tests` 20 test: sis analizi, seçim kuralı, sis düzeyi, parça yerleşimi, farklı sis üretimi.

Arşiv: Ana süreç dışı betikler [`archive/scripts/`](../archive/scripts/) altındadır: ablasyon, süre ölçümü, eski veri hazırlığı. Eski düzene göre yazıldıkları için çalışmaları garanti değildir.
