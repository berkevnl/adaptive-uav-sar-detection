# Uçtan uca hat

> **Bu sayfa:** Uçtan uca hattın (kare → tespit) nasıl çalıştığını ve nasıl kullanılacağını anlatır.

## Kısaca

- Her kare önce analiz edilir; isteğe bağlı olarak iyileştirilir, sonra karolara bölünerek modele verilir.
- Ana mod `none`'dır: iyileştirme yok, yalnızca E0 modeli ve dilimleme.
- Sonuçlar karolardan birleştirilir ve tekrarlayan kutular NMS ile temizlenir.

---

Kod: [`scripts/pipeline.py`](../scripts/pipeline.py) · Giriş noktası: [`run.py`](../run.py)

```
Kare → Bozulma analizi → İyileştirme seçimi → İyileştirme → İnsan tespiti
```

Bölüm ayrıntıları: [DEGRADATION_ANALYSIS.md](DEGRADATION_ANALYSIS.md) (analiz ve seçim) · [ENHANCEMENT.md](ENHANCEMENT.md) (iyileştirme) · [COMPARISON.md](COMPARISON.md) (dilimleme ve model).

---

## Kullanım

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

## Nasıl çalışır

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

## İyileştirme modları

| Mod | Anlamı | Durum |
|---|---|---|
| `none` | Ham (iyileştirme yok) | **Ana sistem** (varsayılan) |
| `adaptive` | Kural tabanlı seçim: sis için DCP, karanlık için CLAHE | Opsiyonel. Sentetik ablasyonda ham modelin altında kaldı |
| `dcp` | Her karede Fast DCP | Ablasyon |
| `clahe` | Her karede LAB-CLAHE | Ablasyon |

Sabit modlarda (`dcp`, `clahe`) analiz yapılmaz ve kenar denetimi kapalıdır. Korumalı mod ve füzyon bu listede yoktur; yalnızca ablasyon betiğinde deneysel olarak bulunur ([`archive/scripts/evaluation/ablation.py`](../archive/scripts/evaluation/ablation.py)). Ayrıntı: [ENHANCEMENT.md](ENHANCEMENT.md).

"Ham + veri artırma" varyantı farklı bir model gerektirir (ayrı eğitim) ve `--weights` ile verilir.

---

## Doğrulama (yerel)

- **Karma kare seti:** 4 gerçek SARD karesi ve bunların sentetik sisli (t = 0,5) ve karanlık (γ = 3) sürümleri (12 kare, 1920×1080, 8 karo). Adaptif mod 12 karenin 12'sinde sınıfı doğru seçti. Dört mod da hatasız çalıştı. Tespit sayıları ground truth olmadan başarım göstermez; karşılaştırma etiketli kümelerde yapıldı.
- **Video girişi** (6 net, 9 sisli, 5 net kare; histerezis 5): sınıf 10. karede (5. ardışık sisli kare) sise, 19. karede (5. ardışık net kare) nete döndü.
- **Tek karo modu, yerel GPU:** analiz ~1 ms, tespit ~11 ms, toplam medyan ~12 ms (iyileştirme olmayan karelerde), iyileştirmeli karelerde ~22 ms. **Bunlar T4 değerleri değildir.** Colab T4 sonuçları (TensorRT FP16: ham ~4,7 ms, iyileştirmeli en kötü yol ~19–24 ms; hedef ≤ 33 ms) [LATENCY.md](LATENCY.md) içindedir.
- **Birim testleri:** `tests/test_pipeline.py` (karo yerleşimi). Model gerektiren kısımlar yukarıdaki elle denemelerle sınandı.

---

## Sınırlılıklar

- İlk kare yavaştır (model ve CUDA ısınması, ~4 s). Süre özeti ilk 5 kareyi atlar.
- Gecikme Colab T4'te ölçüldü, İHA donanımında ölçülmedi. TensorRT motoru `.pt` ile aynı doğruluğu veriyor (640 girdide); karo mAP50'lerin 672 girdili `val` ile ölçüldüğü notu için [LATENCY.md](LATENCY.md).
- Dilimli modda TensorRT için dinamik batch'li motor gerekir (`batch=16, dynamic=True`); statik batch-1 motor 8 karoyu birden alamaz.
- `--half`, kullanılan Ultralytics sürümünde (8.4.212) kullanımdan kalkma uyarısı verir; yalnızca istenirse eklenir.
- Karo başına iyileştirme, bindirmeli bölgelerde aynı pikseli iki kez işler (küçük bir ek maliyet).
- Bozulma analizinin sınırlılıkları geçerlidir (sentetik ayar, bölgeye bağlı hatalı alarm): [DEGRADATION_ANALYSIS.md](DEGRADATION_ANALYSIS.md).
