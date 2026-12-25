# Özgün katkılar

> Hazır model ve yöntemlerin ötesinde projeye bizim eklediğimiz kısımlar, kanıtlarıyla. Henüz yapılmayanlar ayrı işaretli.

> [!NOTE]
> **Hazır bileşenler, özgünlük iddiası yok:** YOLO26n, YOLOv11n, YOLOv8n (Ultralytics), YOLOX-s-lite (TI), Dark Channel Prior, Koschmieder sis modeli, HERIDAL, SARD ve WiSARD veri setleri; karşılaştırmada kullanılan AerialPerson, yehort ve cvit ağırlıkları. AeroHumaze, YOLO26n mimarisinin bu projede eğitilen ağırlığının adıdır; mimari bize ait değildir.

---

## Tamamlanan katkılar

| # | Katkı | Ne yaptık | Kanıt |
|---|---|---|---|
| 1 | Sisli eğitim verisi üretimi | Gerçek karolara parametreli sentetik sis uyguladık; her karonun hem ham hem sis giderilmiş çiftini ve `t`, `A` değerlerini kaydettik | [`scripts/data/`](../scripts/data/README.md) |
| 2 | Sis ölçümü ve düzeyi | Kareyi ~1 ms'de "sisli / net" ayıran, öğrenme gerektirmeyen kural, %96,7 doğruluk. Aynı ölçüt sis yoğunluğuyla −0,94 korelasyonlu; buradan hafif / orta / yoğun düzeyi çıkarıldı | [`scripts/README.md`](../scripts/README.md#sis-ölçümü-ve-giderme) |
| 3 | Parça başına sis giderme + dilimleme hattı | Eğitimle aynı 640×640 parça düzeninde ölçüm, giderme ve tespit; adım 512, NMS IoU 0,3. Tek komutla çalışır | `run.py`, `scripts/pipeline.py` |
| 4 | Ortak değerlendirici ve seçim yöntemi | Dört modeli aynı kodla ölçtük; doğrulama + test bileşik skoru, eşli bootstrap güven aralığı, eşitlik bozucu sıra ve ağırlık duyarlılığı analizi | [`results/README.md`](../results/README.md) |
| 5 | Ayrı, gerçek görüntülü test kümesi | Eğitimde olmayan HERIDAL ve WiSARD görüntüleri; sis sentetik, görüntüler gerçek; hafif / orta / yoğun düzeyler ve insansız görüntüler | [`scripts/data/`](../scripts/data/README.md#test-kümesi) |
| 6 | Olumsuz sonucu da raporlayan ablasyon | Sis gidermenin ham modeli geçmediğini ölçtük; kabul kuralı önceden yazıldı. Bu yüzden standart çalışma ham görüntüdür | [`archive/docs/SURECLER_E0_AYRINTI.md`](../archive/docs/SURECLER_E0_AYRINTI.md) |
| 7 | Değerlendirme girdisi bulgusu | Ultralytics `val` 640 karoyu 672'ye dolgular; aynı model 0,706 yerine 0,742 çıkıyor. İki ölçüm yolunun sayıları karıştırılmıyor | [`results/README.md`](../results/README.md#7-yöntem-notları) |
| 8 | HUD ve yan yana gösterim | Çıktıda görüntü türü, sis düzeyi, insan sayısı ve iyileştirme durumu; ham ve iyileştirilmiş girdiyi tek görüntüde karşılaştıran betik | `scripts/imgproc/hud.py`, `side_by_side.py` |
| 9 | Yoğunluğa duyarlı sis giderme denemesi | `dark` ölçütünden Fast DCP `omega` değeri her kare için seçildi; eşleme yalnızca doğrulamada belirlendi, testte bir kez ölçüldü. Ham modeli geçemedi, kabul edilmedi | [`results/comparison/adaptive_dcp.md`](../results/comparison/adaptive_dcp.md) |
| 10 | Çalışma noktası analizi | Sis gidermeden vazgeçip güven eşiğini doğrulamada taradık: eşik 0,40'ta yanlış alarm yaklaşık %30 azalıyor, F1 artıyor, recall düşüyor. İki mod olarak belgelendi | [`results/README.md`](../results/README.md#sis-giderme-ve-güven-eşiği) |
| 11 | Ölçek uyarlama denemesi | Büyük görünen insanlar için kareyi küçültüp ikinci geçiş eklemek. Doğrulamada mAP50 düştü, testte fark anlamsız; eklenmedi | [`results/README.md`](../results/README.md#küçültülmüş-ek-geçiş) |
| 12 | Veriye dayalı mimari deneme | Hata analizi küçük insanlarda düşük recall gösterdi; bunun üzerine P2 başlığı eklendi. Küçük insanlarda recall artmadı, gecikme arttı; kabul edilmedi | [`results/comparison/mimari_p2.md`](../results/comparison/mimari_p2.md) |
| 13 | Kayıp fonksiyonu denemesi | Küçük kutular için NWD kaybı eklendi. Küçük insanlarda recall düştü, doğrulama mAP50'si düştü; kabul edilmedi | [`results/comparison/mimari_nwd.md`](../results/comparison/mimari_nwd.md) |
| 14 | Hazır modellerle karşılaştırma | Yayımlanmış dört ağırlığı, eğitimdekinden farklı üretilmiş sisli test kümesinde, üç ölçekte, ortak değerlendiriciyle ölçtük. mAP50 AeroHumaze için 0,571, en yakın hazır model için 0,481; yoğun siste AerialPerson-n öne geçiyor | [`results/external/README.md`](../results/external/README.md) |
| 15 | Sis üretimine bağımlılık ölçümü | Aynı test sahnelerine eğitimdekinden farklı bir sis ekledik: bölgesel, daha koyu, bulanıklık ve gürültülü. Sisli görüntülerde AeroHumaze modelinin mAP50'si 0,714'ten 0,547'ye düştü; modelin sis türüne kısmen bağımlı olduğu görüldü | [`results/external/README.md`](../results/external/README.md#4-sis-üretiminin-etkisi) |

---

## Planlanan

| Fikir | Gerekçe |
|---|---|
| SPD-Conv | Adımlı konvolüsyonu bilgi kaybetmeyen dönüşümle değiştirir. P2 ve NWD küçük insanlarda kazandırmadığı için gerekçesi zayıfladı |
| Sis koşullu ağ | Ölçülen sis düzeyini ağa özellik olarak verir. Ham model sisten az etkilendiği için beklenen kazanç düşük |

> [!WARNING]
> Denenmedi; kazanç garantisi yoktur. Sis giderme, ölçek geçişi, P2 başlığı ve NWD kaybı ham modeli geçemedi. Bu yüzden kalan fikirlerin de kazandıracağı varsayılmamalıdır.

---

## Sınırlar

- Sis ölçümü eşikleri sentetik sisle seçildi; gerçek sis görüntüsünde doğrulanmadı.
- Gerçek sisli, insan içeren ve tamamen bağımsız bir test kümesi bulunamadı ve oluşturulamadı. Test, eğitimde kullanılmamış görüntülere eklenen karma sentetik sisle yapıldı; gerçek sis başarımını ölçmez.
- Tek eğitim, tek tohum: küçük farklar gürültü içinde olabilir, bu yüzden güven aralığı raporlanır.
