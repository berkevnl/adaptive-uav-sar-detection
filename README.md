# Zorlu Görüş Koşullarında İHA Görüntülerinde Kazazede Tespiti

*Adaptive Enhancement and Deep Learning-Based Casualty Detection in UAV Imagery Under Challenging Visibility Conditions*

Samsun Üniversitesi · Yazılım Mühendisliği · YZM209 Sayısal Görüntü İşleme (2026–2027 Güz)

> **Bu sayfa:** Projenin ne yaptığını, nasıl çalıştırılacağını ve ne kadar güvenilir olduğunu özetler. Ayrıntılar için aşağıdaki [dokümanlar](#dokümanlar) tablosuna bakın. Terimler için [`docs/SOZLUK.md`](docs/SOZLUK.md).

---

## Kısaca

Sis, pus ve düşük ışık altında çekilmiş İHA görüntülerinde küçük insanları (kazazede) bulan bir sistem.

- **Model:** YOLO26n, tek sınıf (`human`). Görüntü 640×640 karolara bölünerek işlenir.
- **Ana sistem:** E0 modeli, iyileştirme yapılmadan (ham) çalışır. Ağırlık repoda hazırdır (`weights/e0_best.pt`).
- **Opsiyonel:** Koşula göre iyileştirme (sis için Fast DCP, düşük ışık için LAB-CLAHE). Ölçümlerde ana sistemi geçemediği için varsayılan değildir.
- **Kapsam:** Yalnızca görünür bant (RGB). Termal görüntüleme ve hareket bulanıklığı kapsam dışındadır.

![Koşullar](docs/conditions.jpg)

---

## Ana sonuç

Nihai yapılandırma: **E0 (yolo26n) · 640×640 karolar · adım 512 · NMS IoU 0,3 · güven eşiği 0,25**

| Doğrulama kümesi (tam kare, dilimleme) | Kare | mAP50 | Recall | Precision | Kare başına yanlış alarm |
|---|---|---|---|---|---|
| HERIDAL | 165 | 0,657 | 0,786 | 0,464 | 1,72 |
| SARD | 300 | 0,675 | 0,753 | 0,504 | 2,13 |
| **Toplam** | **465** | **0,671** | **0,762** | **0,493** | **1,98** |

- Dilimleme olmadan recall 0,31; dilimlemeyle 0,76.
- Karo düzeyi eğitim metriği (mAP50): 0,743. Tam kare sonucuyla **karşılaştırılamaz**.
- Ayarlar doğrulama kümesinde seçildiği için sonuçlar hafif iyimserdir.

---

## Deneysel bulgular

| Ölçüm | Sonuç | Karar |
|---|---|---|
| İyileştirme ablasyonu (sentetik sis ve karanlık) | E0'da iyileştirme ham modeli geçmedi. E5'te adaptif sisli karelerde +0,03 | Ana sistem: ham E0 |
| Temiz veriyle eğitim (E5) | Genel mAP50 0,579; E0'ın gerisinde | Araştırma modeli |
| Üretilmiş test kümesi (20 görüntü, 10 sisli + 10 karanlık) | Füzyon sisli karelerde +0,034 (tek karşılaştırmada); karanlıkta ham ile eşit | Doğrulanmadı, deneysel |

Ayrıntılar: [ENHANCEMENT.md](docs/ENHANCEMENT.md) · [COMPARISON.md](docs/COMPARISON.md)

> **Önemli:** Üretilmiş test kümesi yapay zekâ aracıyla üretilip elle etiketlendi. Gerçek sis ve gece verisi değildir; gerçek dünya performansı hakkında kanıt sağlamaz. Gerçek drone çekimleriyle doğrulama bir sonraki adımdır.

---

## Hızlı başlangıç

### 1. Kurulum

```bash
pip install -r requirements.txt
```

- Python 3.9 veya üstü.
- GPU için PyTorch'u CUDA sürümüyle kurun ([pytorch.org](https://pytorch.org)). CUDA yoksa çıkarım CPU'da çalışır ve yavaştır.
- Ultralytics 8.4.212 ile test edildi.

### 2. Çalıştırın

E0 ağırlığı repoda hazırdır (`weights/e0_best.pt`). Ek bir işlem gerekmez.

```bash
python run.py ornek.jpg       # tek görüntü
python run.py kareler/        # görüntü klasörü
python run.py ucus.mp4        # video
```

### 3. Çıktıları inceleyin

Her çalıştırma `out/<tarih_saat>/` klasörüne yazar:

| Dosya | İçerik |
|---|---|
| `<kare>.jpg` | Tespit kutuları çizilmiş görüntü |
| `detections.csv` | Kare adı, kutu koordinatları (x1, y1, x2, y2) ve güven skoru |
| `ozet.txt` | Kare başına koşul, uygulanan iyileştirme, tespit sayısı ve süre; toplam özet |

Ekrandaki özet satırı örneği:

```
test9_sisli_jpeg.rf.d9f97f7dcf8f89d18a0a3fdcc1f8de88.jpg sınıf=net      yöntem={'yok': 8}    tespit=  4   27.5 ms
```

- `sınıf`: `net`, `sis` veya `karanlik`
- `yöntem`: her karoya uygulanan iyileştirme (`yok` = ham)

### Seçenekler

| Seçenek | Varsayılan | Açıklama |
|---|---|---|
| `--weights <yol>` | `weights/e0_best.pt` | Farklı bir YOLO ağırlığı |
| `--out <klasör>` | `out/` | Çıktı klasörü |
| `--enhance` | `none` | `none`: ham (ana sistem). `adaptive`: koşula göre iyileştirme (opsiyonel). `dcp`, `clahe`: deneyler |
| `--conf <değer>` | `0.25` | Güven eşiği. Düşürmek kaçan insanları azaltır, yanlış alarmı artırır |
| `--device <cihaz>` | otomatik | `0` (GPU) ya da `cpu` |

Tümü için: `python run.py --help`

### Sorun giderme

| Hata | Çözüm |
|---|---|
| `Ağırlık dosyası bulunamadı` | `weights/e0_best.pt` dosyasının yerinde olduğunu kontrol edin, ya da `--weights` ile yol verin |
| `Eksik paket(ler)` | `pip install -r requirements.txt` |
| `Kaynak bulunamadı` | Yolu kontrol edin; boşluk içeren yolları tırnak içine alın |
| Video açılmıyor | Videoyu MP4 (H.264) olarak dönüştürüp yeniden deneyin |
| Çok yavaş | GPU kullanılmıyor olabilir. İlk kareler ısınma nedeniyle yavaştır |

### Sonuçları yorumlarken

- Tespit sayısı doğruluk değildir. Kritik kararlar için insan kontrolü gerekir.
- Model dikey (kuşbakışı) görüntülere ve bu veri setinin koşullarına göre eğitildi. Farklı yükseklik, kamera ya da bölgede performans düşebilir.

---

## Nasıl çalışır

```
Kare → Analiz (160×120, ~1 ms) → Koşul kararı → İyileştirme (her karoya ayrı) → YOLO26n → NMS → Tespitler
```

1. **Analiz:** Kare küçültülür, dört ölçüt çıkarılır.
2. **Karar:** Sis, karanlık ya da net. Videoda 5 ardışık kare beklenir.
3. **İyileştirme:** Yalnızca `adaptive` modunda seçilir; ana modda uygulanmaz.
4. **Dilimleme:** 640×640 karolar, adım 512 (%20 bindirme).
5. **Birleştirme:** Karo kutuları kare koordinatına taşınır, NMS (IoU 0,3) uygulanır.

Ayrıntı: [PIPELINE.md](docs/PIPELINE.md) · [DEGRADATION_ANALYSIS.md](docs/DEGRADATION_ANALYSIS.md)

---

## Proje yapısı

```
run.py              Tek komutla çalıştırma
weights/            Ana model ağırlığı (e0_best.pt)
scripts/            Ana süreç betikleri (ayrıntı: scripts/README.md)
model_results/      Eğitim sonuçları: E0 (ana), E5 (araştırma)
docs/               Dokümanlar
colab_notebooks/    Colab eğitim defteri
tests/              Birim testleri
archive/            Ana süreç dışı deneyler ve yardımcı betikler
```

---

## Geliştirici kullanımı

```bash
# Eğitim
python scripts/training/train_experiment.py --data <dataset> --work <work_dir> --out model_results/<deney>/yolo26n --model yolo26n --title "..." --change "..."

# Dilimleme ile tam kare mAP
PROJECT_ROOT=<proje> python scripts/evaluation/tiling.py map --model <model.pt> --out map_results.csv --holdout

# Birim testleri
python -m unittest discover -s tests -v
```

Betikler yol bilgisini ortam değişkenlerinden okur: `PROJECT_ROOT`, `HERIDAL_ROOT`, `HERIDAL_FULL_ROOT`. Ayrıntı: [scripts/README.md](scripts/README.md)

---

## Veri

Veri setleri ve karolar repoda **yoktur**. Kaynaklar, bölmeler ve lisans durumları: [DATASET.md](docs/DATASET.md)

HERIDAL ve SARD kendi lisanslarına tabidir. WiSARD ve Cyprus verileri eğitimde kullanılmadan önce lisans teyidi gerektirir.

---

## Hedef durumu

| Hedef | Durum |
|---|---|
| H1 · Veri seti ve sentetik bozulma | Tamamlandı |
| H2 · İyileştirme modülleri ve bozulma analizi | Tamamlandı. Tür doğruluğu %93,4; eşikler gerçek veride doğrulanmadı |
| H3 · Model eğitimi ve ablasyon | yolo26n seçildi (Colab). E0–E5 ve iyileştirme ablasyonu tamamlandı |
| H4 · Uçtan uca hat ve gecikme | Tamamlandı (kısmen). Hat tamam; T4'te gecikme hedefi karşılandı (ham 4,7 ms, iyileştirmeli en kötü yol ~19–24 ms). FP16/TensorRT doğruluk kaybı yok (aynı 640 girdide `.pt` 0,7062, TensorRT 0,7060); karo mAP50 değerleri 672 girdili `val` ile ölçüldü (640 düz girdide E0 0,706). Ayrıntı: [LATENCY.md](docs/LATENCY.md) |
| H5 · Kendi test seti | Kısmen. Üretilmiş 20 görüntülük pilot tamamlandı; gerçek drone verisi bekleniyor |
| H6 · Raporlama ve açık kaynak | Sürüyor |

---

## Sınırlamalar

- Veri küçük: tek sınıf, sahne çeşitliliği az, yüksekten çekilmiş insan az.
- Gerçek sis ve gece İHA verisi yok. Üretilmiş pilot küme gerçek dünya performansını göstermez.
- İyileştirmenin tespite katkısı ablasyonda kanıtlanamadı; ana sistem ham modeldir.
- Bozulma eşikleri sentetik sis ve karanlıkla ayarlandı. Net karelerde hatalar bölgeye bağlı (HERIDAL BRS: gölgeli güneşli sahneler karanlık sanılıyor). Karma bozulma (sis + karanlık) kapsam dışıdır.
- Gecikme Colab T4'te ölçüldü (hedef ≤ 33 ms karşılandı) ama İHA donanımında (ör. Jetson) ölçülmedi. Karo düzeyi mAP50 değerleri Ultralytics `val`'ın 672×672 dolgulu girdisiyle ölçüldü; sistemin kullandığı 640×640 düz girdide E0'ın genel karo mAP50'si 0,706'dır ([LATENCY.md](docs/LATENCY.md)).
- Karo düzeyi ve tam kare ölçümleri birbiriyle karşılaştırılamaz.

---

## Lisans

Henüz belirlenmedi. Veri setlerinin lisansları ayrıdır.

---

## Dokümanlar

| Doküman | Ne anlatır |
|---|---|
| [SOZLUK.md](docs/SOZLUK.md) | Kullanılan terimler (mAP50, recall, karo, NMS, ablasyon…) |
| [PIPELINE.md](docs/PIPELINE.md) | Uçtan uca hat, modlar, kullanım |
| [DEGRADATION_ANALYSIS.md](docs/DEGRADATION_ANALYSIS.md) | Sis ve karanlığın nasıl ölçüldüğü, eşikler, dayanıklılık |
| [ENHANCEMENT.md](docs/ENHANCEMENT.md) | Fast DCP ve LAB-CLAHE, kalite, ablasyon sonuçları |
| [COMPARISON.md](docs/COMPARISON.md) | Model seçimi, E5, karşılaştırmalar, pilot |
| [DATASET.md](docs/DATASET.md) | Veri setleri, bölmeler, temiz veri seti |
| [ERROR_ANALYSIS.md](docs/ERROR_ANALYSIS.md) | Kaçan insanlar, yanlış alarmlar, genelleme |
| [LATENCY.md](docs/LATENCY.md) | T4 gecikmesi, TensorRT, n/s karşılaştırması, FP16 doğruluk kaybı |
| [model_results/README.md](model_results/README.md) | Eğitim sonuçları özeti |
| [scripts/README.md](scripts/README.md) | Betikler ve ortam değişkenleri |
| [colab_notebooks/README.md](colab_notebooks/README.md) | Colab eğitim ve gecikme defterleri |
