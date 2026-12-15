# Gecikme ve TensorRT (H4, Colab T4)

> **Bu doküman:** H4 hedeflerinin (gecikme ≤ 33 ms, FP16 kaynaklı mAP50 kaybı ≤ 1 puan, n/s karşılaştırması) Colab T4'te ölçülmüş sonuçlarını verir.

## Özet

| Hedef | Sonuç |
|---|---|
| Gecikme ≤ 33 ms (tek 640×640 giriş, TensorRT FP16) | **Karşılandı (medyan).** Ham sistem 4,6–4,8 ms. En kötü yol (iyileştirmeli) medyan 19,5–24,3 ms. İyileştirmeli yollarda p95 bir ölçümde 33 ms'yi aştı (aşağıda). |
| FP16 kaynaklı mAP50 kaybı ≤ 1 puan | **Karşılandı (aynı girdide).** Aynı 640×640 girdide `.pt` 0,7062, TensorRT FP16 0,7060 (fark 0,02 puan). Colab'daki 3,6 puanlık görünür fark dışa aktarmadan değil, Ultralytics `.pt` doğrulamasının 672×672 dolgulu girdi kullanmasından geliyordu (aşağıda). |
| n/s karşılaştırması | TensorRT'de n 4,45 ms, s 5,02 ms (fark 0,6 ms). Seçim hıza değil doğruluğa dayanır. |

Ortam: Tesla T4, torch 2.14.1, ultralytics 8.4.212, TensorRT 11.5. Her yapılandırma için 50 ısınma ve 300 ölçüm karesi. Betik: [`latency_t4.ipynb`](../colab_notebooks/latency_t4.ipynb). Ham çıktılar: [`model_results/T4_gecikme/`](../model_results/T4_gecikme/). Aşağıdaki aralıklar iki tam çalıştırmanın en düşük ve en yüksek değeridir.

## Uçtan uca gecikme (tek 640×640, `pipeline.py --mode single`)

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

## Tam kare (1920×1080, dilimli mod, 8 karo) — bilgi amaçlı

| Motor | Süre | FPS |
|---|---|---|
| `.pt` FP32 | 39,7–41,7 ms | 24–25 |
| `.pt` FP16 | 30,9–34,5 ms | 29–32 |
| TensorRT FP16, dinamik batch | 22,1–22,6 ms | 44–45 |

Dilimli modda 16'lı karo grupları verildiği için statik batch-1 motor kullanılamaz; dinamik batch'li motor (`batch=16, dynamic=True`) gerekir. Bu girdi, gerçek bir kareden değil, doğrulama karolarından birleştirilmiş bir karedir.

## n ve s karşılaştırması (yalnızca model, TensorRT FP16)

| Model | Ön işlem | Çıkarım | Son işlem | Toplam |
|---|---|---|---|---|
| yolo26n | 0,97 | 2,11 | 1,37 | 4,45 ms |
| yolo26s (Drive'daki eğitilmiş) | 0,99 | 2,57 | 1,46 | 5,02 ms |

Yerel `.pt` ölçümündeki "s yaklaşık iki kat yavaş" farkı TensorRT'de 0,6 ms'ye iniyor. n'in seçilme gerekçesi doğruluktur (genel mAP50 0,732'ye karşı 0,719) ve tutarlılıktır; hız farkı küçüktür.

## Doğruluk "kaybı": dışa aktarma kayıp yaratmıyor, `.pt` doğrulaması 672 girdi kullanıyor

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

**Bir önceki "NMS başlığı" denemesi geçersizdir:** [`latency_nms_experiment.json`](../model_results/T4_gecikme/latency_nms_experiment.json) içinde `.pt` değerleri 672 girdiyle, ONNX değerleri 640 girdiyle ölçüldü; karşılaştırma bu fark yüzünden karışmıştı. Dosya ham veri olarak duruyor.


## Sonuç ve dağıtım kararı

- Dağıtım için TensorRT **FP16** motoru uygundur: doğruluğu `.pt` ile aynı (640 girdide), FP32 motorun getirisi yok, gecikmesi birkaç ms fazla (ham yolda ~1 ms, iyileştirmeli yollarda 0,3–4,7 ms).
- Ana sistem ham E0'dır (iyileştirme kapalı); bu yolda gecikme 5 ms civarıdır ve bütçenin çok altındadır.
- Raporda FP16 doğruluk hedefi "karşılandı" yazılabilir, ancak karo mAP50 değerlerinin Ultralytics `val`'ın 672 girdisiyle ölçüldüğü (640 düz girdide E0 0,706) açıkça belirtilmelidir.

## Sınırlılıklar

- Gecikme yalnızca Colab T4'te ölçüldü; İHA'da kullanılacak bilgisayar (ör. Jetson) için ölçüm yok.
- İyileştirme adımı CPU'da çalıştı; GPU'ya taşınırsa süre düşebilir (ölçülmedi).
- 672 dolgunun neden doğruluğu artırdığı bilinmiyor; tam kare dilimli hatta aynı kazancın gelip gelmediği ölçülmedi. Teşhis yerelde (RTX 5060), kendi AP50 hesabımızla yapıldı; bu hesap Ultralytics'in doğrulamasıyla ONNX/TensorRT 640 satırlarında birebir uyuştu.
- Çalışma noktası ölçümü karo düzeyinde ve basit bir açgözlü eşleştirmeyle yapıldı; Ultralytics'in kendi precision/recall değerleriyle birebir aynı değildir.
