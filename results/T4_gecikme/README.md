# T4 gecikme ölçümü: ham çıktılar

Colab T4'te bir Colab defteriyle (repodan kaldırıldı) alınan ham çıktılar. Yorumlanmış sonuçlar: [docs/SCRIPTS.md](../../docs/SCRIPTS.md#gecikme-ve-tensorrt-colab-t4).

| Dosya | İçerik |
|---|---|
| `latency_summary.txt` | Defterin metin özeti (gecikme tabloları, mAP50, otomatik hüküm) |
| `latency_results.csv` | Yapılandırma başına aşama süreleri (medyan ve p95) |
| `latency_accuracy.csv` | Karo düzeyi mAP50: `.pt` FP32/FP16, batch 1/16, TensorRT FP32/FP16 |
| `latency_diagnosis.json` | ONNX FP32 mAP50 ve conf 0,25'te precision/recall/TP/FP/FN |
| `latency_nms_experiment.json` | NMS başlığı denemesi (**geçersiz**, aşağıya bakın) |

## Okurken dikkat

- Bu dosyalar defterin **ilk sürümüyle** alındı. `latency_summary.txt` sonundaki "Diagnosis" ve "H4 ... accuracy criterion NOT MET" satırları, TensorRT'yi varsayılan `.pt` doğrulamasıyla (`rect=True`, 672×672 dolgulu girdi) karşılaştırıyordu. Bu karşılaştırma adil değildi: aynı girdide (640×640) `.pt` 0,7062, TensorRT 0,7060'tır. Güncel yorum için `docs/SCRIPTS.md` kullanılmalı; defter bu hükmü düzeltecek biçimde güncellendi.
- `latency_nms_experiment.json` içinde `.pt` değerleri 672 girdiyle, ONNX değerleri 640 girdiyle ölçüldü; başlık karşılaştırması bu fark yüzünden karışmıştır.
- Gecikme tablosundaki `.pt` satırları Colab'da gürültülüdür; karşılaştırma için TensorRT satırlarına güvenilir.
- Dosyalar iki tam çalıştırmanın en son halidir; `docs/SCRIPTS.md` aralıkları iki çalıştırmanın en düşük ve en yüksek değeridir.
