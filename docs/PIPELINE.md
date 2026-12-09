# Uçtan uca hat (`scripts/pipeline.py`)

Kare → bozulma analizi → iyileştirme seçimi → iyileştirme → insan tespiti. Bölümlerin ayrıntıları: [`DEGRADATION_ANALYSIS.md`](DEGRADATION_ANALYSIS.md) (analiz ve seçim), [`ENHANCEMENT.md`](ENHANCEMENT.md) (iyileştirme), [`COMPARISON.md`](COMPARISON.md) (dilimleme).

## Kullanım
```
python scripts/pipeline.py --weights <best.pt> --source <görüntü | klasör | video> \
    [--mode tiled|single] [--enhance adaptive|none|dcp|clahe] [--hysteresis N] \
    [--conf 0.25] [--device 0] [--half] [--save-dir out/] [--csv detections.csv]
```
Ağırlık olarak `.pt` ya da TensorRT `.engine` dosyası verilebilir. Kod içinde kullanım:
```python
from pipeline import Pipeline
pipe = Pipeline("best.pt", mode="tiled", enhance="adaptive")
boxes, scores, info = pipe.process(frame)   # frame: BGR uint8
```
`info`: sınıf kararı (`class`, `raw_class`), uygulanan yöntemler (`methods`: yöntem → karo sayısı), analiz ölçütleri ve aşama başına süre (`analysis_ms`, `enhance_ms`, `detect_ms`, `nms_ms`, `total_ms`).

## Nasıl çalışır
| Adım | `tiled` (tam kare, nihai yöntem) | `single` (gecikme ölçümü) |
|---|---|---|
| 1. Analiz ve karar | Tüm kare için bir kez (160×120, ~1 ms) | Aynı |
| 2. İyileştirme | **Her 640×640 karoya ayrı** | Karenin tamamına (640×640 olmalı) |
| 3. Tespit | Karolar 16'lık gruplarla YOLO'ya verilir, kutular kare koordinatına taşınır | Tek giriş |
| 4. NMS | Karolar arası NMS (IoU 0,3) | Aynı |

Karo adımı 512 (%20 bindirme), güven eşiği 0,25, NMS IoU 0,3: `tiling.py` ile aynı nihai ayarlar.

**Neden karo başına iyileştirme?** Model, bozulma ve iyileştirmenin 640×640 karo başına uygulandığı veriyle eğitildi; çıkarımda da aynısı yapılır. DCP'nin atmosfer ışığı kestirimi de karo başına yapılır. Ayrıca DCP süresi karo boyutuyla sınırlı kalır (4000×3000 bir kareye tek seferde uygulamak yavaş ve eğitimden farklı olurdu).

**Histerezis:** Seçici durum tutar (yöntem değişimi için ardışık kare sayar). Video için varsayılan 5 kare. Bir klasördeki görüntüler birbirinin devamı olmadığından görüntü girdilerinde varsayılan 1'dir (her görüntü tek başına karara bağlanır).

## Ablasyon modları (H5)
`--enhance` ile aynı karolar farklı hatlardan geçirilebilir:

| Mod | Anlamı |
|---|---|
| `adaptive` | Kural tabanlı seçim (önerilen hat) |
| `none` | Ham (iyileştirme yok) |
| `dcp` | Her karede Fast DCP |
| `clahe` | Her karede LAB-CLAHE |

Sabit modlarda analiz yapılmaz ve kenar denetimi kapalıdır (saf "hep uygula"). "Ham + veri artırma" varyantı farklı bir model gerektirir (ayrı eğitim); `--weights` ile verilir.

## Doğrulama (yerel)
- 4 gerçek SARD karesi ve bunların sentetik sisli (t = 0,5) ve karanlık (γ = 3) sürümleri (12 kare, 1920×1080, 8 karo): adaptif mod 12 karenin 12'sinde sınıfı doğru seçti. Dört mod da hatasız çalıştı. Tespit sayıları ground truth olmadan başarım göstermez; karşılaştırma H5'te eşleştirilmiş ve etiketli olarak yapılacak.
- Video girişi (6 net, 9 sisli, 5 net kare, histerezis 5): sınıf 10. karede (5. ardışık sisli kare) sise, 19. karede (5. ardışık net kare) nete döndü.
- Tek karo modu, yerel GPU: analiz ~1 ms, tespit ~11 ms, toplam medyan ~12 ms (iyileştirme olmayan karelerde), iyileştirmeli karelerde ~22 ms. **Bunlar T4 değerleri değildir**; H4 gecikme hedefi (≤ 33 ms) Colab T4'te ayrıca ölçülecek.
- Birim testleri: `tests/test_pipeline.py` (karo yerleşimi). Model gerektiren kısımlar yukarıdaki elle denemelerle sınandı.

## Sınırlılıklar
- İlk kare yavaştır (model ve CUDA ısınması, ~4 s). Süre özeti ilk 5 kareyi atlar.
- Gecikme T4'te ölçülmedi; TensorRT FP16 dönüşümü ve mAP kaybı ölçümü yapılmadı (H4).
- `--half`, kullanılan Ultralytics sürümünde (8.4.212) kullanımdan kalkma uyarısı veriyor; yalnızca istenirse eklenir.
- Karo başına iyileştirme, bindirmeli bölgelerde aynı pikseli iki kez işler (küçük bir ek maliyet).
- Bozulma analizinin sınırlılıkları aynen geçerlidir (sentetik ayar, bölgeye bağlı hatalı alarm): [`DEGRADATION_ANALYSIS.md`](DEGRADATION_ANALYSIS.md).
