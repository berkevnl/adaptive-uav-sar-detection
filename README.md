# Zorlu Görüş Koşullarındaki İHA Görüntülerinde Uyarlanabilir İyileştirme ve Derin Öğrenmeyle Kazazede Tespiti

*Adaptive Enhancement and Deep Learning-Based Casualty Detection in UAV Imagery Under Challenging Visibility Conditions*

Samsun Üniversitesi, Yazılım Mühendisliği — YZM209 Sayısal Görüntü İşleme (2026-2027 Güz)

## Amaç ve kapsam
Sis, pus ve düşük ışık nedeniyle bozulan İHA arama-kurtarma görüntülerinde küçük insanları (kazazede) tespit etmek.

Öneri planı: her karede bozulmayı hafif ölçütlerle sınıflandırıp uygun klasik iyileştirmeyi (Fast DCP veya LAB-CLAHE) seçmek, ardından YOLO26 ile tek sınıflı (`human`) tespit yapmak. Bozulma analizi ve kural tabanlı seçim modülü hazır ([`docs/DEGRADATION_ANALYSIS.md`](docs/DEGRADATION_ANALYSIS.md)); uçtan uca akışa bağlandı ([`docs/PIPELINE.md`](docs/PIPELINE.md)); tespite katkısının ölçülmesi (H5) bekliyor. Aşağıdaki sonuçlarda iyileştirme kullanılmıyor.

Kapsam: yalnızca görünür bant (RGB). Termal görüntüleme ve hareket bulanıklığı kapsam dışıdır.

![Koşullar](docs/conditions.jpg)

## Ana sonuç
Şu anki nihai yapılandırma: **E0 modeli (yolo26n) + 640×640 karolarla dilimleme (adım 512) + NMS IoU 0,3 + conf 0,25**.

| Küme (tam kare, dilimleme) | Kare | mAP50 | Recall | Precision | Kare başına yanlış alarm |
|---|---|---|---|---|---|
| HERIDAL doğrulama | 165 | 0,657 | 0,786 | 0,464 | 1,72 |
| SARD doğrulama | 300 | 0,675 | 0,753 | 0,504 | 2,13 |
| Doğrulama toplam | 465 | 0,671 | 0,762 | 0,493 | 1,98 |

- Tek geçişli (karo yok) çıkarımda recall 0,31; dilimlemeyle 0,76'ya çıkıyor.
- Karo düzeyinde eğitim metriği genel mAP50: 0,743 (SARD temiz 0,776, HERIDAL temiz 0,777). Bu sayı tam kare mAP50 ile karşılaştırılamaz.
- Hedefler: SARD temiz mAP50 ≥ 0,80 karşılanmadı; HERIDAL temiz ≥ 0,70 karo düzeyinde karşılandı, tam karede karşılanmadı.
- Doğrulama sonuçları, ayarların bu kümelerde seçildiği için hafif iyimserdir.

Ayrıntılar: [`docs/COMPARISON.md`](docs/COMPARISON.md), [`model_results/`](model_results/README.md).

## Hedef durumu

| Hedef | Öneri planı | Durum |
|---|---|---|
| H1 | Veri seti ve sentetik bozulma hattı (~2.750 eğitim, 550 doğrulama karosu) | Tamamlandı |
| H2 | Fast DCP ve LAB-CLAHE; 160×120 bozulma analizi, eşik araması, histerezis | Tamamlandı: tür doğruluğu %93,4 (hedef ≥ %90), analiz ~1 ms. Eşikler sentetik bozulmayla ayarlı, gerçek veride doğrulanmadı |
| H3 | YOLO26s ve YOLO26n eğitimi, ablasyon | yolo26s ve yolo26n Colab'da eğitildi; yolo26n seçildi. Ablasyon yerine veri ve çıkarım deneyleri yapıldı (E0–E4) |
| H4 | TensorRT FP16 ile gecikme ve çıkarım yöntemi | Dilimleme yöntemi sabitlendi; analiz, seçim, iyileştirme ve tespit `pipeline.py` içinde tek akışta birleşti. TensorRT yok; T4'te gecikme ölçülmedi |
| H5 | 100 görüntülük kendi test seti, zorlu koşul testleri | Başlanmadı |
| H6 | Raporlama ve açık kaynak kod | Sürüyor. Haftalık ilerleme: [`PROCESS.md`](PROCESS.md) |

## Yapı

```
scripts/            Betikler: data, imgproc, training, evaluation, pipeline.py (ayrıntı: scripts/README.md)
tests/              Birim testleri (python -m unittest discover -s tests -v)
colab_notebooks/    Colab eğitim defteri (ayrıntı: colab_notebooks/README.md)
model_results/      Deney sonuçları ve karşılaştırmalar (ayrıntı: model_results/README.md)
docs/               Karşılaştırma, veri, iyileştirme, bozulma analizi, hat ve hata analizi dokümanları
PROCESS.md          Haftalık yapılanlar
requirements.txt
```

## Kurulum
```bash
pip install -r requirements.txt
```
Eğitim için CUDA destekli GPU önerilir (yerel: RTX 5060 Laptop, 8 GB). Ultralytics sürümü: 8.4.212.

## Veri
Veri setleri ve karolar repoda **yoktur**. Eğitilmiş ağırlıklar (`*.pt`) yerel `model_results/*/egitim/weights/` klasörlerindedir; `.gitignore` gereği git'e girmezler. Kaynaklar ve lisans durumları `docs/DATASET.md` içindedir.
HERIDAL ve SARD kendi lisanslarına tabidir; WiSARD ve Cyprus verileri eğitimde kullanılmadan önce lisans teyidi gerektirir.

## Kullanım (örnek)
```bash
# Eğitim
python scripts/training/train_experiment.py --data <dataset> --work <work_dir> --out model_results/<deney>/yolo26n --model yolo26n --title "..." --change "..."

# Uçtan uca hat: analiz, iyileştirme seçimi, iyileştirme, tespit (görüntü, klasör veya video)
python scripts/pipeline.py --weights <best.pt> --source <kare | klasör | video> --save-dir out/

# Birim testleri
python -m unittest discover -s tests -v

# Dilimleme ile tam kare mAP (repo kökünden)
PROJECT_ROOT=<proje> python scripts/evaluation/tiling.py map --model <model.pt> --out map_results.csv --holdout
```
Betikler yol bilgisini ortam değişkenlerinden okur: `PROJECT_ROOT`, `HERIDAL_ROOT`, `HERIDAL_FULL_ROOT`, `CYPRUS_ROOT`, `MANIPAL_ROOT`, `WISARD_ROOT`.

## Sınırlamalar
- Veri küçük ve sınırlı: tek sınıf, sahne çeşitliliği az, yüksekten çekilmiş insanlar az.
- Bağımsız test kümesi yok; kendi 100 görüntülük test seti (H5) henüz derlenmedi.
- İyileştirmenin (ve adaptif seçimin) tespite katkısı henüz ölçülmedi; H5 ablasyonu bekliyor. İyileştirme parametreleri görüntü kalitesine göre sabitlendi, tespite göre optimize edilmedi.
- Bozulma analizinin eşikleri sentetik sis ve karanlıkla ayarlandı, gerçek veride doğrulanmadı. Net karelerde hatalı alarm bölgeye bağlı (HERIDAL BRS bölgesinde gölgeli güneşli sahneler karanlık sanılıyor). Karma bozulma (sis + karanlık) kapsam dışı. Ayrıntı: [`docs/DEGRADATION_ANALYSIS.md`](docs/DEGRADATION_ANALYSIS.md).
- Gecikme (≤ 33 ms) T4'te ölçülmedi; TensorRT FP16 yapılmadı.
- Karo düzeyi ölçümler ile tam kare ölçümler birbiriyle karşılaştırılamaz.

## Lisans
Henüz belirlenmedi (karar bekleniyor). Veri setlerinin lisansları ayrıdır.
