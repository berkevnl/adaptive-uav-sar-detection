# Betikler ve süreç modülleri

> **Bu sayfa:** Repodaki tüm betiklerin ve süreç modüllerinin (uçtan uca hat, iyileştirme, bozulma analizi, hata analizi, gecikme) tek yerde anlatımı. Model karşılaştırma sonuçları ve nihai model seçimi: [RESULTS.md](RESULTS.md).

> **Sayıların kapsamı:** Aşağıdaki iyileştirme, hata analizi ve gecikme sayıları, yeni veri setiyle karşılaştırma yapılmadan önceki **E0 modeli (yolo26n, eski karma veri seti)** ile ölçülmüştür. Yöntemin davranışını gösterirler; nihai model için sayılar [RESULTS.md](RESULTS.md) içindedir. Eski E0/E5 model karşılaştırması: [`archive/docs/COMPARISON_E0_E5.md`](../archive/docs/COMPARISON_E0_E5.md).

## İçindekiler

1. [Betik haritası](#betik-haritası)
2. [Uçtan uca hat](#uçtan-uca-hat)
3. [İyileştirme modülleri](#iyileştirme-modülleri)
4. [Bozulma analizi ve iyileştirme seçimi](#bozulma-analizi-ve-iyileştirme-seçimi)
5. [Hata analizi](#hata-analizi)
6. [Gecikme ve TensorRT](#gecikme-ve-tensorrt-colab-t4)

---

## Betik haritası

Ana süreç betikleri dört klasörde toplanır. Uçtan uca hat `pipeline.py` bunların üstündedir. Deney ve yardımcı betikler [`archive/scripts/`](../archive/scripts/) altındadır.

Betikler proje kökünden çalıştırılır: `python scripts/<klasör>/<betik>.py`. Klasörler arası içe aktarma `scripts/` kökünden yapılır (`from imgproc.enhance import fast_dcp`); her betik bu kökü kendisi ekler, `PYTHONPATH` gerekmez.

---

### Yapı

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

### data/

| Betik | Görev |
|---|---|
| `prepare_dataset.py` | HERIDAL ve SARD kaynaklarından 640×640 karo veri seti üretir; manifest, etiket ve önizleme çıktıları verir |

### imgproc/

| Betik | Görev |
|---|---|
| `degrade.py` | Sentetik sis (Koschmieder) ve düşük ışık (gama + gürültü) bozulması |
| `enhance.py` | Fast DCP (sis) ve LAB-CLAHE (düşük ışık) iyileştirmesi |
| `analyze.py` | Kareyi 160×120'ye küçültüp dört ölçüt çıkarır: `mean`, `std`, `dark` (karanlık kanal haritasının p5'i), `low` (parlaklığın p5'i). ~1 ms. Karar vermez, yalnızca ölçer |
| `select_enhancement.py` | Kural tabanlı seçim (`EnhancementSelector`): Fast DCP, LAB-CLAHE ya da işlem yok. Histerezis (5 ardışık kare) ve Sobel kenar enerjisi denetimi (düşerse ham kare). Eşikler dosyanın başında |

### training/

| Betik | Görev |
|---|---|
| `train_experiment.py` | Bir deneyi eğitir, doğrulama alt kümelerinde ölçer ve model klasörünü (sonuç CSV'si ve README) üretir |
| `yolox_exp.py` | TI `edgeai-yolox` çatalı için YOLOX-s-lite deney tanımı (aynı veri, aynı bölme, 100 epoch, tohum 42). Veri ve çıktı yolu `YOLOX_VERI` ve `YOLOX_CIKTI` ortam değişkenleriyle verilir. Ultralytics ile farkları dosyanın başındaki açıklamada |

### evaluation/

| Betik | Görev |
|---|---|
| `evaluate.py` | Eğitilmiş modelleri doğrulama alt kümelerinde ölçer |
| `ap50_predict_path.py` | Karo düzeyi AP50'yi `predict` yolundan hesaplar; girdi boyutu `--pad` ile belirlenir. `.pt`, ONNX ve TensorRT'yi aynı girdide karşılaştırmak için kullanıldı ([Gecikme](#gecikme-ve-tensorrt-colab-t4)) |
| `analyze_errors.py` | Kaçan insanlar, yanlış alarmlar, koşul etkisi ve girdi boyutu analizi. `train_experiment.py` tarafından kullanılır |
| `compare_models.py` | Dört modeli **tek ortak değerlendiriciyle** karşılaştırır (Ultralytics ve YOLOX aynı dilimleme, aynı AP kodu). Alt komutlar: `run` (bir model, bir küme → JSON), `report` (tablolar, eeşli bootstrap güven aralıkları), `select` (doğrulama + test bileşik skoru ve seçim kuralı). Sonuçlar: [RESULTS.md](RESULTS.md) |
| `tiling.py` | Dilimleme çıkarımı. Alt komutlar: `compare` (tek geçiş ve dilimleme), `sweep` (conf × NMS IoU), `variants` (adım, TTA, 800 px), `map` (tam kare mAP50; `--holdout`) |
| `tune_thresholds.py` | Doğrulama setinde ızgara aramayla bozulma eşiklerini seçer (`docs/thresholds.json`); tür doğruluğunu ve karışıklık matrisini raporlar. `select_enhancement.py` ve testler bu kuralı kullanır |

### pipeline.py

Tek giriş noktası: kare → `analyze` → `select_enhancement` → seçilen iyileştirme (her karoya ayrı) → YOLO26 → NMS. Çıktı: tespit kutuları, seçilen yöntem ve aşama başına süre.

- **Modlar:** `tiled` (tam kare, ana yöntem) ve `single` (tek 640 giriş, gecikme ölçümü)
- **`--enhance`:** `none` (varsayılan, ana sistem), `adaptive`, `dcp`, `clahe`
- Ayrıntı: [Uçtan uca hat](#uçtan-uca-hat)

**Örnekler:**

```bash
python run.py <kaynak>                                                     # tek komut (önerilen)
python scripts/pipeline.py --weights <best.pt> --source <kaynak> --save-dir out/
python scripts/data/prepare_dataset.py --help
python scripts/evaluation/tiling.py map --model <best.pt> --out map_results.csv --holdout
python scripts/training/train_experiment.py --data <dataset> --work <work_dir> --out results/training/<model> --model yolo26n --title "..." --change "..."
```

Colab'da `scripts/` klasörünün tamamı (alt klasörleriyle) `/content/iha/scripts` altına yüklenmelidir.

---

### Testler

```bash
python -m unittest discover -s tests -v
```

- `tests/test_degradation.py`: analiz ölçütleri, kural, histerezis, kenar denetimi ve bozulma üreteci
- `tests/test_pipeline.py`: karo yerleşimi

Veri setine ve model ağırlığına gerek yoktur. Bozulma analizinin ayrıntıları: [Bozulma analizi](#bozulma-analizi-ve-iyileştirme-seçimi).

---

### Ortam değişkenleri

| Değişken | Kullanıldığı yer | Anlamı |
|---|---|---|
| `PROJECT_ROOT` | `tiling.py`; `tune_thresholds.py` için `--data` varsayılanı (`$PROJECT_ROOT/dataset`) | Proje kökü: `dataset/`, `sardd.v1-aaa.yolo26/` gibi klasörlerin bulunduğu yer |
| `HERIDAL_ROOT` | `tiling.py` | Doğrulama için HERIDAL kopyası (VOC) |
| `HERIDAL_FULL_ROOT` | `tiling.py` | Tam HERIDAL (32 kareli holdout için) |

---

### Sonuç ve veri sütunları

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

### Arşiv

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

---

## Uçtan uca hat
### Kısaca

- Her kare önce analiz edilir; isteğe bağlı olarak iyileştirilir, sonra karolara bölünerek modele verilir.
- Ana mod `none`'dır: iyileştirme yok, yalnızca E0 modeli ve dilimleme.
- Sonuçlar karolardan birleştirilir ve tekrarlayan kutular NMS ile temizlenir.

---

Kod: [`scripts/pipeline.py`](../scripts/pipeline.py) · Giriş noktası: [`run.py`](../run.py)

```
Kare → Bozulma analizi → İyileştirme seçimi → İyileştirme → İnsan tespiti
```

Bölüm ayrıntıları: [Bozulma analizi](#bozulma-analizi-ve-iyileştirme-seçimi) (analiz ve seçim) · [İyileştirme](#iyileştirme-modülleri) (iyileştirme) · [RESULTS.md](RESULTS.md) (dilimleme ve model).

---

### Kullanım

**Tek komut (önerilen):**

```bash
python run.py <kaynak>                 # görüntü, klasör ya da video
```

**Ayrıntılı komut:**

```bash
python scripts/pipeline.py --weights <best.pt> --source <görüntü | klasör | video> \
    [--mode tiled|single] [--enhance none|adaptive|dcp|clahe] [--hysteresis N] \
    [--conf 0.25] [--device 0] [--half] [--save-dir out/] [--csv detections.csv]
```

**Kod içinde:**

```python
from pipeline import Pipeline
pipe = Pipeline("best.pt", mode="tiled")       # varsayılan enhance="none"
boxes, scores, info = pipe.process(frame)      # frame: BGR uint8
```

`info` alanları: sınıf kararı (`class`, `raw_class`), uygulanan yöntemler (`methods`: yöntem → karo sayısı), analiz ölçütleri ve aşama süreleri (`analysis_ms`, `enhance_ms`, `detect_ms`, `nms_ms`, `total_ms`).

Ağırlık olarak `.pt` ya da TensorRT `.engine` dosyası verilebilir.

---

### Nasıl çalışır

| Adım | `tiled` (tam kare, ana mod) | `single` (gecikme ölçümü) |
|---|---|---|
| 1. Analiz ve karar | Kare için bir kez (160×120, ~1 ms) | Aynı |
| 2. İyileştirme | **Her 640×640 karoya ayrı** | Karenin tamamına (640×640 olmalı) |
| 3. Tespit | Karolar 16'lık gruplarla YOLO'ya; kutular kare koordinatına taşınır | Tek giriş |
| 4. Birleştirme | Karolar arası NMS (IoU 0,3) | Aynı |

Karo adımı 512 (%20 bindirme), güven eşiği 0,25, NMS IoU 0,3. Bu ayarlar `tiling.py` ile aynıdır.

**Neden karo başına iyileştirme?** Model, bozulma ve iyileştirmenin 640×640 karo başına uygulandığı veriyle eğitildi; çıkarım da aynı şekilde yapılır. DCP'nin atmosfer ışığı kestirimi de karo başına yapılır. Ayrıca DCP süresi karo boyutuyla sınırlı kalır; 4000×3000 bir kareye tek seferde uygulamak hem yavaş hem de eğitimden farklı olurdu.

**Histerezis:** Seçici yöntem değişimi için ardışık kare sayar. Video için varsayılan 5 kare. Görüntü girdilerinde varsayılan 1'dir, çünkü klasördeki görüntüler birbirinin devamı değildir.

---

### İyileştirme modları

| Mod | Anlamı | Durum |
|---|---|---|
| `none` | Ham (iyileştirme yok) | **Ana sistem** (varsayılan) |
| `adaptive` | Kural tabanlı seçim: sis için DCP, karanlık için CLAHE | Opsiyonel. Sentetik ablasyonda ham modelin altında kaldı |
| `dcp` | Her karede Fast DCP | Ablasyon |
| `clahe` | Her karede LAB-CLAHE | Ablasyon |

Sabit modlarda (`dcp`, `clahe`) analiz yapılmaz ve kenar denetimi kapalıdır. Korumalı mod ve füzyon bu listede yoktur; yalnızca ablasyon betiğinde deneysel olarak bulunur ([`archive/scripts/evaluation/ablation.py`](../archive/scripts/evaluation/ablation.py)). Ayrıntı: [İyileştirme](#iyileştirme-modülleri).

"Ham + veri artırma" varyantı farklı bir model gerektirir (ayrı eğitim) ve `--weights` ile verilir.

---

### Doğrulama (yerel)

- **Karma kare seti:** 4 gerçek SARD karesi ve bunların sentetik sisli (t = 0,5) ve karanlık (γ = 3) sürümleri (12 kare, 1920×1080, 8 karo). Adaptif mod 12 karenin 12'sinde sınıfı doğru seçti. Dört mod da hatasız çalıştı. Tespit sayıları ground truth olmadan başarım göstermez; karşılaştırma etiketli kümelerde yapıldı.
- **Video girişi** (6 net, 9 sisli, 5 net kare; histerezis 5): sınıf 10. karede (5. ardışık sisli kare) sise, 19. karede (5. ardışık net kare) nete döndü.
- **Tek karo modu, yerel GPU:** analiz ~1 ms, tespit ~11 ms, toplam medyan ~12 ms (iyileştirme olmayan karelerde), iyileştirmeli karelerde ~22 ms. **Bunlar T4 değerleri değildir.** Colab T4 sonuçları (TensorRT FP16: ham ~4,7 ms, iyileştirmeli en kötü yol ~19–24 ms; hedef ≤ 33 ms) [Gecikme](#gecikme-ve-tensorrt-colab-t4) içindedir.
- **Birim testleri:** `tests/test_pipeline.py` (karo yerleşimi). Model gerektiren kısımlar yukarıdaki elle denemelerle sınandı.

---

### Sınırlılıklar

- İlk kare yavaştır (model ve CUDA ısınması, ~4 s). Süre özeti ilk 5 kareyi atlar.
- Gecikme Colab T4'te ölçüldü, İHA donanımında ölçülmedi. TensorRT motoru `.pt` ile aynı doğruluğu veriyor (640 girdide); karo mAP50'lerin 672 girdili `val` ile ölçüldüğü notu için [Gecikme](#gecikme-ve-tensorrt-colab-t4).
- Dilimli modda TensorRT için dinamik batch'li motor gerekir (`batch=16, dynamic=True`); statik batch-1 motor 8 karoyu birden alamaz.
- `--half`, kullanılan Ultralytics sürümünde (8.4.212) kullanımdan kalkma uyarısı verir; yalnızca istenirse eklenir.
- Karo başına iyileştirme, bindirmeli bölgelerde aynı pikseli iki kez işler (küçük bir ek maliyet).
- Bozulma analizinin sınırlılıkları geçerlidir (sentetik ayar, bölgeye bağlı hatalı alarm): [Bozulma analizi](#bozulma-analizi-ve-iyileştirme-seçimi).

---

## İyileştirme modülleri
### Kısaca

- **Fast DCP** sisi giderir, **LAB-CLAHE** karanlığı aydınlatır. Görüntüyü temizlerler.
- Ama insanı daha belirgin yapmazlar (kişi kontrastı değişmez).
- E0 ile yapılan ablasyonda ham model en iyi sonucu verdi. İyileştirme varsayılan değildir.

---

Kod: [`scripts/imgproc/enhance.py`](../scripts/imgproc/enhance.py)

**Özet:** Fast DCP ve LAB-CLAHE görüntüyü temizler ama insanı daha belirgin yapmaz. Ablasyonda ana modeli (E0) geçemedi. Ana sistem ham çıkarımdır; iyileştirme opsiyoneldir.

---

### Yöntemler

| Yöntem | Hedef | Adımlar | Parametreler |
|---|---|---|---|
| **Fast DCP** | Sis | Karanlık kanal önseli. Karanlık kanal, atmosfer ışığı ve iletim haritası 1/4 ölçekte kestirilir, yönlendirilmiş filtreyle tam çözünürlüğe taşınır | `patch=15, omega=0.85, t0=0.1, radius=60, eps=1e-3, sub=4` |
| **LAB-CLAHE** | Düşük ışık | 3×3 medyan filtre, ardından LAB uzayının L kanalında CLAHE | `median=3, clip=3.0, grid=4` |

> Eğitim verisinin yarısı bu parametrelerle üretildi. Parametreler değişirse veri yeniden üretilmeli ve modeller yeniden eğitilmelidir.

---

### Kalite

120 eğitim karosu üzerinde, temiz orijinale göre (yarısı SARD, yarısı HERIDAL):

| Girdi | PSNR (dB) | SSIM | Kişi kontrastı |
|---|---|---|---|
| Temiz (referans) | — | 1,000 | 0,395 |
| Sisli | 13,23 | 0,752 | 0,384 |
| Sisli + Fast DCP | **22,53** | **0,939** | 0,384 |
| Karanlık | 11,20 | 0,459 | 0,393 |
| Karanlık + LAB-CLAHE | 14,83 | 0,560 | 0,395 |

Parametreler görüntü ölçütleriyle seçildi. Kişi/arka plan kontrastında anlamlı artış yok: iyileştirme görüntüyü temizler, insanı daha belirgin yapmaz.

### Süre

Hedef: 640×640 karede ≤ 10 ms.

| Ortam | İş parçacığı | Fast DCP medyan (p95) | LAB-CLAHE medyan (p95) |
|---|---|---|---|
| Yerel CPU (Intel) | 32 | 8,32 ms (11,83) | 2,58 ms (3,69) |
| Yerel CPU | 1 | 7,62 ms (8,66) | 4,66 ms (5,04) |
| Colab CPU, 1. oturum | 2 | 17,5 ms | 11,8 ms |
| Colab CPU, 2. oturum | 2 | 8,8 ms | 10,3 ms |

Hedef yerel bilgisayarda medyanda sağlanıyor; Colab CPU'sunda güvenilir biçimde sağlanmıyor.

---

### Tespite katkı: ablasyon

**Ölçüm:** SARD doğrulama (300 kare) ve HERIDAL holdout (32 kare). Her kare üç koşulda: temiz, sentetik sis, sentetik karanlık. Metrik: mAP50 (tüm nokta AP). Tüm yöntemlerde aynı kareler kullanıldı.

#### E0 (ana model)

| Yöntem | Temiz | Sis | Karanlık |
|---|---|---|---|
| **Ham (iyileştirme yok)** | **0,678** | **0,674** | **0,493** |
| Her karede Fast DCP | 0,650 | 0,650 | 0,472 |
| Her karede LAB-CLAHE | 0,618 | 0,628 | 0,476 |
| Adaptif (kural tabanlı seçim) | 0,677 | 0,651 | 0,472 |
| Korumalı (ham ile iyileştirilmişten yüksek skor) | 0,679 | 0,663 | 0,479 |
| Füzyon (ham ve iyileştirilmiş birleştirme) | 0,678 | 0,675 | 0,496 |

#### E5 (temiz veriyle eğitilmiş)

| Yöntem | Temiz | Sis | Karanlık |
|---|---|---|---|
| Ham | 0,607 | 0,530 | 0,352 |
| Her karede Fast DCP | 0,542 | 0,560 | 0,313 |
| Her karede LAB-CLAHE | 0,527 | 0,510 | 0,313 |
| Adaptif | 0,606 | **0,560** | 0,314 |
| Adaptif + karanlıkta gürültü azaltma | 0,605 | 0,560 | 0,331 |
| Adaptif, güçlü sis eşiği | 0,608 | 0,564 | 0,314 |

#### Okuma

- **E0'da iyileştirme ham modeli geçmedi.** Adaptif sisli karelerde 0,651 (ham 0,674), karanlıkta 0,472 (ham 0,493). Her karede DCP ve CLAHE temiz karelerde de zarar verdi.
- **Korumalı mod** ham modelin altında kaldı (sis 0,663, karanlık 0,479). Toplam skor ölçütü daha fazla kutuyu tercih ettiği için yanlış alarmı artırdı (sis: 2,34'ten 2,68'e).
- **Füzyon** teknik kabul kriterini geçti (sis +0,001, karanlık +0,003). Fark gürültü düzeyinde. Sisli yanlış alarm 2,34'ten 2,16'ya düştü; mAP'te belirgin kazanç yok.
- **E5'te adaptif** sisli karelerde +0,03 kazandırdı (0,530 → 0,560); kazancın çoğu SARD'da. E5 genel olarak E0'ın altında olduğu için ana model olamaz.

**Kabul kuralı:** İyileştirme, ham modeli genel mAP50'de en az 0,03 geçmedikçe varsayılan yapılmaz. Bu kriter hiçbir yöntemde sağlanmadı.

**Not:** Tek ölçüm, tek seed. Farklar 0,01–0,03 mertebesinde; tekrarlanabilirlikleri ayrıca doğrulanmadı.

---

### Üretilmiş test kümesi (pilot)

20 görüntü (10 sisli, 10 karanlık, 1920×1080). Yapay zekâ aracıyla üretilip elle etiketlendi. **Gerçek bir kayıt değildir**; gerçek sis ve gece verisinin yerini tutmaz. E0 ile dört yöntem aynı görüntüler üzerinde karşılaştırıldı ([RESULTS.md](RESULTS.md)).

Sonuç yönü ablasyonla tutarlı: sisli karelerde füzyon ham modelin üzerinde görünüyor (+0,035; tek karşılaştırmada güven aralığı sıfırı dışarıda bırakıyor). Karanlıkta ham model en iyi ya da eşit.

---

### Sınırlılıklar

- Parametreler görüntü kalitesi ölçütleriyle (PSNR, SSIM) sabitlendi; **tespit başarımına göre optimize edilmedi** ve komşu değerlerle sistematik bir karşılaştırma yapılmadı. Optimum olduğu iddia edilmez.
- İyileştirme görüntüyü temizler ama kişiyi daha belirgin yapmaz (kişi kontrastı sabit). Karanlıkta LAB-CLAHE zayıf kalır (PSNR +3,6 dB, SSIM 0,56).
- Ablasyon sentetik bozulmayla yapıldı. Fast DCP, sentetik sisin ters modeline dayanır; bu nedenle sentetik sisteki sonuçlar gerçek sisteki sonuçlardan daha iyi görünebilir. Gerçek sis verisi bu riski ölçmenin tek yoludur.
- Pilot kümede gerçek dağılım doğrulanmadı.
- Parametreler değişirse veri yeniden üretilip model yeniden eğitilmelidir; bu nedenle şimdilik sabit tutulmuştur.
- Hangi karenin hangi yöntemle işleneceği ayrı bir modülde belirlenir: [Bozulma analizi](#bozulma-analizi-ve-iyileştirme-seçimi).

---

## Bozulma analizi ve iyileştirme seçimi
### Kısaca

- Kare 160×120'ye küçültülür, dört ölçüt hesaplanır (~1 ms).
- İki eşik kullanılır: sis için `dark ≥ 0,21`, karanlık için `low ≤ 0,06`. Diğer durumlar net sayılır.
- Doğruluk %93,4. Eşikler sentetik bozulmayla seçildi; gerçek veride henüz doğrulanmadı.

---

Her kareyi hafif ölçütlerle üç sınıftan birine ayırır: **net**, **sis** veya **karanlık**. Sınıfa göre iyileştirme seçilir. Yöntem öğrenme gerektirmez; her karar dört ölçüte ve iki eşiğe dayanır.

**Kod:** [`analyze.py`](../scripts/imgproc/analyze.py) · [`select_enhancement.py`](../scripts/imgproc/select_enhancement.py) · [`tune_thresholds.py`](../scripts/evaluation/tune_thresholds.py) · [`robustness_sweep.py`](../archive/scripts/evaluation/robustness_sweep.py) · **Testler:** [`tests/test_degradation.py`](../tests/test_degradation.py)

---

### İşleyiş

1. **Analiz:** Kare 160×120'ye küçültülür, dört ölçüt çıkarılır (~1 ms).
2. **Kural:** Tek karelik sınıf kararı.
3. **Histerezis:** Sınıf değişimi için yeni sınıf **5 ardışık karede** görülmelidir.
4. **İyileştirme:** Sis → Fast DCP, karanlık → LAB-CLAHE, net → işlem yok.
5. **Kenar denetimi:** İyileştirilmiş karenin Sobel kenar enerjisi hamdan düşükse ham kare kullanılır.

### Ölçütler

| Ölçüt | Hesap | Kullanım |
|---|---|---|
| `mean` | Gri ortalama | Tanılama (kuralda yok) |
| `std` | Gri standart sapma (RMS kontrast) | Tanılama (kuralda yok) |
| `dark` | Karanlık kanal haritasının (min(B,G,R), 5×5 aşındırma) **alt %5 dilimi** | Sis: gerçek sis her yere taban seviyesi ekler, harita hiçbir yerde koyulaşmaz |
| `low` | Gri parlaklığın **alt %5 dilimi** | Karanlık: gama karartması gölgeleri siyaha ezer |

### Kural

```
dark >= 0,21   →  sis
low  <= 0,06   →  karanlık
diğer          →  net
```

Sis önce kontrol edilir. Sis ve karanlığın aynı karede olduğu karma bozulma kapsam dışıdır.

### Eşik seçimi

Doğrulama setindeki 242 temiz kareden üç sürüm üretildi: net (olduğu gibi), sentetik sis ve sentetik karanlık (toplam 726 örnek). Veri setindeki `*_iyi` karolar iyileştirilmiş olarak kayıtlı olduğu için analiz amacıyla yeniden üretildi. İki eşik ızgara aramayla seçildi; kaynak görüntülerin yarısında arandı, diğer yarısında test edildi.

| | Değer |
|---|---|
| Eşikler | `t_haze` = 0,21 · `t_black` = 0,06 |
| Dengeli doğruluk (tüm veri) | **%93,4** (hedef ≥ %90) |
| Görülmemiş yarıda | %92,2 |

| Gerçek \ Tahmin | net | sis | karanlık |
|---|---|---|---|
| net | 210 | 15 | 17 |
| sis | 0 | 242 | 0 |
| karanlık | 16 | 0 | 226 |

Sis hiç kaçmıyor, sis ile karanlık karışmıyor. Hatalar net ile bozulmuş kareler arasında.

#### Ölçütlerin seçimi

| Deneme | Sonuç |
|---|---|
| `dark` ortalaması + `mean` + `std` | %80,7. `std` işe yaramadı; ana hata karanlığın net sanılmasıydı |
| Karanlık için en koyu %1 (p1) | net↔karanlık %94,8, ama küçük siyah nesnelere duyarlı |
| p1 yerine **p5** | Daha sağlam; genel %89,7 (sis↔net hatası öne çıktı) |
| Sis için ek `std`, `low` ya da `mean` koşulu | Fark yok (%89,8–89,9) |
| Sis için karanlık kanal ortalaması yerine **haritanın p5'i** | sis↔net %91,7 → %96,9 |

### Dayanıklılık (sabit şiddet)

Eşikler rastgele şiddetli bozulmayla seçildi. Burada sabit şiddetlerle denendi ([`robustness.csv`](robustness.csv)). Doğru sınıflanan oran:

| Sis (t, A = 0,9) | 0,9* | 0,8 | 0,7 | 0,6 | 0,5 | 0,4 | 0,3 | 0,2* |
|---|---|---|---|---|---|---|---|---|
| Doğru | 0,18 | 0,82 | 1,00 | 1,00 | 1,00 | 1,00 | 1,00 | 1,00 |

| Karanlık (gama) | 1,2* | 1,5* | 2,0 | 2,5 | 3,0 | 3,5 | 4,0 | 5,0* |
|---|---|---|---|---|---|---|---|---|
| Doğru | 0,29 | 0,61 | 0,76 | 0,86 | 0,94 | 0,97 | 0,98 | 1,00 |

(\*) Eğitim aralığının dışında (t = 0,3–0,8, gama 2–4). Net karelerde doğru sınıflama %86,8.

Orta ve güçlü bozulmada dayanıklı. Çok hafif bozulmalar kaçıyor; bu karelerde bozulma zaten az.

### Kenar enerjisi denetimi

İyileştirilmiş / ham kenar enerjisi oranı (242 kare):

| Durum | p5 | Medyan | p95 | Oran < 1 |
|---|---|---|---|---|
| Sis + DCP | 1,34 | 1,91 | 3,27 | 0 |
| Karanlık + CLAHE | 1,22 | 1,77 | 2,81 | 0 |
| Net + DCP (yanlış alarm) | 0,97 | 1,09 | 1,43 | 28 |
| Net + CLAHE (yanlış alarm) | 1,48 | 1,98 | 2,83 | 0 |

Gerçek sis ve karanlıkta denetim hiç tetiklenmez. Yanlış DCP'nin yaklaşık %12'sini yakalar; yanlış CLAHE'yi yakalamaz (CLAHE gürültüyü de büyütüp kenar enerjisini artırır). Eşik 1,0.

### Sınırlılıklar

- **Sentetik ayar:** Eşikler kendi ürettiğimiz sentetik sis (Koschmieder, sabit t ve A) ve karartma (gama + gürültü) ile seçildi. Gerçek sis ve gece görüntüleri farklı davranabilir; gerçek veride doğrulanmadı. Hem gerçek bozulma hem insan etiketi içeren açık bir İHA seti bulunamadı.
- **İyimser doğruluk:** Test, aynı bozulma üretecinin görülmemiş kaynak görüntülerine uygulandı.
- **Bölgeye bağlı hata:** Net karelerdeki hatalar belirli HERIDAL bölgelerinde toplanıyor.
  - SARD: 132/132 net doğru.
  - HERIDAL BLA: 8/9 kare sis sanılıyor. Karolar soluk, gri tonlu, kısmen doğal pus içeriyor olabilir (etiket gürültüsü).
  - HERIDAL SB: 7/31 kare sis sanılıyor.
  - HERIDAL BRS: 17/35 kare karanlık sanılıyor (güneşli sahnede koyu çam ve derin gölge). Bu **gerçek bir hata**; `mean` ve `p95` ile ayrılamıyor, ayıran her kesim gerçek karanlığın %40–55'ini de kaçırıyor. Etkisi H5'te ölçülecek.
- **Tek veri seti:** Eşikler HERIDAL ve SARD sahnelerine göre ayarlı. Başka kamera ve bölge için yeniden ayarlanmalı.
- **Geniş siyah nesneler** ve çok koyu net sahneler karanlık sanılabilir; parlak, düşük doygunluklu sahneler sis sanılabilir.

### Yeniden üretme

```bash
python scripts/evaluation/tune_thresholds.py --data <dataset> --out docs/thresholds.json
python archive/scripts/evaluation/robustness_sweep.py --data <dataset> --thresholds docs/thresholds.json --out docs/robustness.csv
python -m unittest discover -s tests -v
```

Eşikler değişirse `select_enhancement.py` içindeki `THRESHOLDS` elle güncellenmelidir. Kural bu dosyada ve `tune_thresholds.py` içinde aynıdır; bir test ikisinin aynı sonucu verdiğini denetler.

---

## Hata analizi
### Kısaca

- Küçük insanlar (0–24 px) en çok kaçırılan grup.
- Karanlık ve iyileştirilmemiş görüntülerde recall düşük.
- Ana sorun genelleme: eğitimde mAP50 ~0,97, doğrulamada ~0,77.

---

Doğrulama kümesinde (673 insan) conf 0,25 ve IoU 0,5 ile yapılan ölçüm. Ayrıntılı tablolar analiz çıktılarında; burada özet var.

---

### Kaçan insanlar

| Model | Toplam recall | Recall (conf 0,05) | İnsansız karoda alarm |
|---|---|---|---|
| yolo26s | 0,695 | 0,808 | 11 / 55 |
| **yolo26n** | 0,672 | 0,785 | 7 / 55 |

**Boyut:** En çok kaçan grup küçük insanlar (0–24 px, HERIDAL). yolo26n'de bu grupta recall 0,545; conf 0,05'te 0,818. SARD'da 24–32 px aralığı da zayıf (0,250).

**Koşul:** En düşük recall karanlık ve iyileştirilmemiş görüntülerde. yolo26n için:
- SARD karanlık-ham: 0,576; karanlık-iyileştirilmiş: 0,588
- HERIDAL karanlık-ham: 0,476

**Kaynak:** SARD'ın 892–1129 kare bloğu (0,643) ve 1264–1336 bloğu (0,346) zayıf. HERIDAL'da BRS grubu (0,400) zayıf.

### Yanlış alarmlar (yolo26n)

En sık yanlış alarm arka plan öğelerinden geliyor: SARD'da 64, HERIDAL'da 59 arka plan. İki kaynakta da kayık ya da kutu benzeri nesneler 35–37 adet.

### Genelleme

Eğitim ve doğrulama arasında belirgin fark var. Temiz karolarda eğitim mAP50 yaklaşık 0,97, doğrulama 0,77–0,78. **Ana sorun genellemedir.**

### Girdi boyutu (eğitim yapmadan)

640 px girdi, 800 ve 960 px'e göre genel olarak daha iyi ya da eşit. 800 px ikinci geçiş ek kazanç sağlamadı ve yanlış alarmı artırdığı için alınmadı.

---

## Gecikme ve TensorRT (Colab T4)
### Özet

| Hedef | Sonuç |
|---|---|
| Gecikme ≤ 33 ms (tek 640×640 giriş, TensorRT FP16) | **Karşılandı (medyan).** Ham sistem 4,6–4,8 ms. En kötü yol (iyileştirmeli) medyan 19,5–24,3 ms. İyileştirmeli yollarda p95 bir ölçümde 33 ms'yi aştı (aşağıda). |
| FP16 kaynaklı mAP50 kaybı ≤ 1 puan | **Karşılandı (aynı girdide).** Aynı 640×640 girdide `.pt` 0,7062, TensorRT FP16 0,7060 (fark 0,02 puan). Colab'daki 3,6 puanlık görünür fark dışa aktarmadan değil, Ultralytics `.pt` doğrulamasının 672×672 dolgulu girdi kullanmasından geliyordu (aşağıda). |
| n/s karşılaştırması | TensorRT'de n 4,45 ms, s 5,02 ms (fark 0,6 ms). Seçim hıza değil doğruluğa dayanır. |

Ortam: Tesla T4, torch 2.14.1, ultralytics 8.4.212, TensorRT 11.5. Her yapılandırma için 50 ısınma ve 300 ölçüm karesi. Ölçüm defteri (Colab) repodan kaldırıldı; ham çıktılar aşağıda. Ham çıktılar: [`results/T4_gecikme/`](../results/T4_gecikme/). Aşağıdaki aralıklar iki tam çalıştırmanın en düşük ve en yüksek değeridir.

### Uçtan uca gecikme (tek 640×640, `pipeline.py --mode single`)

Girdi: eğitimde olmayan doğrulama karoları. `adaptive` satırında akış üçte biri temiz, üçte biri sisli, üçte biri karanlık olduğundan karelerin yaklaşık üçte ikisi iyileştirilir. `dcp` ve `clahe` her karede zorlanan en kötü yollardır.

| Motor | Yol | Medyan (ms) | p95 (ms) |
|---|---|---|---|
| TensorRT FP16 | ham (ana sistem) | 4,6–4,8 | 5,6–6,0 |
| TensorRT FP16 | adaptif | 22,0–24,3 | 25,6–37,3 |
| TensorRT FP16 | hep DCP | 19,5–22,7 | 26,2–26,6 |
| TensorRT FP16 | hep CLAHE | 20,1–21,9 | 22,3–32,7 |
| TensorRT FP32 | ham | 5,6 | 6,3–6,4 |
| TensorRT FP32 | adaptif | 26,7–27,1 | 38,1–40,5 |
| `.pt` FP32 | ham | 11,8–13,7 | 13,7–20,0 |

- Süreyi belirleyen iyileştirme adımıdır (ham 4,7 ms, iyileştirmeli yollar 20 ms civarı). Bu adım Colab CPU'sunda çalışır ve ölçümler arası değişkendir.
- Adaptif yolda p95 bir çalıştırmada 25,6 ms, diğerinde 37,3 ms çıktı. Medyan hedefi tutuyor, kuyruk değeri CPU paylaşımına duyarlı.
- `.pt` değerleri gürültülü (aynı model "yalnızca model" ölçümünde 15,4 ms). Karşılaştırma için TensorRT satırlarına güvenilir.
- Bu değerler T4 değerleridir. Gerçek İHA donanımı (ör. Jetson) için ölçülmedi.

### Tam kare (1920×1080, dilimli mod, 8 karo) — bilgi amaçlı

| Motor | Süre | FPS |
|---|---|---|
| `.pt` FP32 | 39,7–41,7 ms | 24–25 |
| `.pt` FP16 | 30,9–34,5 ms | 29–32 |
| TensorRT FP16, dinamik batch | 22,1–22,6 ms | 44–45 |

Dilimli modda 16'lı karo grupları verildiği için statik batch-1 motor kullanılamaz; dinamik batch'li motor (`batch=16, dynamic=True`) gerekir. Bu girdi, gerçek bir kareden değil, doğrulama karolarından birleştirilmiş bir karedir.

### n ve s karşılaştırması (yalnızca model, TensorRT FP16)

| Model | Ön işlem | Çıkarım | Son işlem | Toplam |
|---|---|---|---|---|
| yolo26n | 0,97 | 2,11 | 1,37 | 4,45 ms |
| yolo26s (Drive'daki eğitilmiş) | 0,99 | 2,57 | 1,46 | 5,02 ms |

Yerel `.pt` ölçümündeki "s yaklaşık iki kat yavaş" farkı TensorRT'de 0,6 ms'ye iniyor. n'in seçilme gerekçesi doğruluktur (genel mAP50 0,732'ye karşı 0,719) ve tutarlılıktır; hız farkı küçüktür.

### Doğruluk "kaybı": dışa aktarma kayıp yaratmıyor, `.pt` doğrulaması 672 girdi kullanıyor

Colab'da aynı doğrulama kümelerinde, karo düzeyi mAP50 (Ultralytics `val`, batch 1):

| Küme | `.pt` FP32 | `.pt` FP16 | ONNX FP32 | TensorRT FP32 | TensorRT FP16 |
|---|---|---|---|---|---|
| Genel | 0,7421 | 0,7430 | 0,7062 | 0,7062 | 0,7060 |
| SARD temiz | 0,7708 | 0,7701 | 0,7414 | 0,7414 | 0,7415 |
| HERIDAL temiz | 0,7773 | 0,7765 | 0,7240 | 0,7240 | 0,7228 |

İlk bakışta dışa aktarma 3,6 puan kayıp yaratıyor gibi görünüyordu. FP16 (`.pt` FP16 kayıpsız), batch boyutu ve NMS başlığı tek başına açıklamadı. Yerel RTX 5060'ta aynı E0 ağırlığıyla yapılan ek denemeler asıl nedeni gösterdi (kendi AP50 hesabımız: [`scripts/evaluation/ap50_predict_path.py`](../scripts/evaluation/ap50_predict_path.py)):

| Ölçüm (genel, 550 doğrulama karosu) | mAP50 |
|---|---|
| `.pt` `val` varsayılan (`rect=True`) | 0,7421 |
| `.pt` `val`, `rect=False` (batch 1 ve 16) | 0,7062 / 0,7061 |
| `.pt` `predict` yolu, 640×640 düz girdi (kendi AP50 hesabımız) | 0,7062 |
| ONNX `predict` yolu, 640×640 düz girdi (kendi AP50 hesabımız) | 0,7062 |
| `.pt` `predict` yolu, tek kenarına 16 px gri dolgu ekli 672×672 girdi (kendi AP50 hesabımız) | **0,7421** |

**Neden:** Ultralytics `.pt` doğrulamasında varsayılan olarak dikdörtgen girdi (`rect=True`) kullanır ve girdi boyutunu `ceil(640/32 + 0,5) × 32 = 672`'ye yuvarlar; 640×640 karo, etrafı gri (114) dolguyla 672×672 olarak modele verilir. Dışa aktarılan modeller sabit 640×640 girdi alır ve `rect` kullanamaz. Yani fark dışa aktarmadan değil, **iki farklı girdi boyutundan** geliyor: aynı `.pt` modeli 640 düz girdide 0,706, 16 px dolguyla 672'de 0,742 veriyor. ONNX ve TensorRT, `.pt`'nin 640'taki davranışını birebir yeniden üretiyor.

Sonuçlar:
- **Dışa aktarma kayıpsızdır.** FP16 hedefi (≤ 1 puan) asıl sorulması gereken karşılaştırmada (aynı girdi, `.pt` 640 ve TensorRT 640) karşılanır: 0,7062 ve 0,7060, fark 0,02 puan.
- **Raporlanan karo mAP50 değerleri 672 girdiyle ölçüldü.** Projedeki tüm karo düzeyi mAP50'ler (E0 0,743 vb.) bu varsayılan doğrulamadan geldi. Deneyler arası karşılaştırmalar aynı yolla yapıldığı için göreli sonuçlar geçerli. Ama sistemin gerçekte kullandığı 640×640 düz girdide E0'ın genel karo mAP50'si **0,706** (SARD temiz 0,741, HERIDAL temiz 0,724; HERIDAL ≥ 0,70 hedefi yine karşılanır). Tam kare ölçümler (recall 0,76, mAP50 0,671) `predict` yoluyla yapıldığı için bu farktan etkilenmedi.
- **Olası bir iyileştirme:** karoları 16 px gri dolguyla 672'ye taşımak modelin karo mAP50'sini 0,706'dan 0,742'ye çıkarıyor (eğitim gerektirmez, hesap maliyeti yaklaşık %10). Tam kare dilimli hatta aynı kazancın gelip gelmediği ölçülmedi. Neden işe yaradığı bilinmiyor (olası bir açıklama: eğitimde mozaik artırma gri dolgulu kenarlar üretiyor; test edilmedi).

**Çalışma noktasında (conf 0,25, 550 doğrulama karosu, kendi eşleştirmemizle IoU ≥ 0,5, 640 girdi):**

| Model | Precision | Recall | TP / FP / FN |
|---|---|---|---|
| `.pt` FP32 | 0,676 | 0,715 | 481 / 231 / 192 |
| TensorRT FP32 | 0,676 | 0,715 | 481 / 231 / 192 |
| TensorRT FP16 | 0,673 | 0,713 | 480 / 233 / 193 |

`.pt` ve motor arasında en fazla bir tespitlik fark var. Düşük eşikte (conf 0,001, 60 karo) kutu sayıları da aynı (`.pt` 1001, ONNX 1002).

**Bir önceki "NMS başlığı" denemesi geçersizdir:** [`latency_nms_experiment.json`](../results/T4_gecikme/latency_nms_experiment.json) içinde `.pt` değerleri 672 girdiyle, ONNX değerleri 640 girdiyle ölçüldü; karşılaştırma bu fark yüzünden karışmıştı. Dosya ham veri olarak duruyor.


### Sonuç ve dağıtım kararı

- Dağıtım için TensorRT **FP16** motoru uygundur: doğruluğu `.pt` ile aynı (640 girdide), FP32 motorun getirisi yok, gecikmesi birkaç ms fazla (ham yolda ~1 ms, iyileştirmeli yollarda 0,3–4,7 ms).
- Ana sistem ham E0'dır (iyileştirme kapalı); bu yolda gecikme 5 ms civarıdır ve bütçenin çok altındadır.
- Raporda FP16 doğruluk hedefi "karşılandı" yazılabilir, ancak karo mAP50 değerlerinin Ultralytics `val`'ın 672 girdisiyle ölçüldüğü (640 düz girdide E0 0,706) açıkça belirtilmelidir.

### Sınırlılıklar

- Gecikme yalnızca Colab T4'te ölçüldü; İHA'da kullanılacak bilgisayar (ör. Jetson) için ölçüm yok.
- İyileştirme adımı CPU'da çalıştı; GPU'ya taşınırsa süre düşebilir (ölçülmedi).
- 672 dolgunun neden doğruluğu artırdığı bilinmiyor; tam kare dilimli hatta aynı kazancın gelip gelmediği ölçülmedi. Teşhis yerelde (RTX 5060), kendi AP50 hesabımızla yapıldı; bu hesap Ultralytics'in doğrulamasıyla ONNX/TensorRT 640 satırlarında birebir uyuştu.
- Çalışma noktası ölçümü karo düzeyinde ve basit bir açgözlü eşleştirmeyle yapıldı; Ultralytics'in kendi precision/recall değerleriyle birebir aynı değildir.
