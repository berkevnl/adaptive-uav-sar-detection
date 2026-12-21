# Sözlük

> Projede geçen terimlerin kısa açıklamaları.

---

## Görüntü ve tespit

| Terim | Açıklama |
|---|---|
| **Kare** | Tam bir görüntü ya da videodan alınan tek çerçeve |
| **Karo (parça)** | Kareden kesilen 640×640 piksellik parça. Model parçalar üzerinde çalışır |
| **Dilimleme** | Büyük kareyi birbirine biraz bindirilmiş parçalara bölme. Sınırdaki insan kaçmaz |
| **Adım (stride)** | Parçalar arası kaydırma. Adım 512, parça 640 → %20 bindirme |
| **Kutu** | Bir insanın etrafına çizilen dikdörtgen (x1, y1, x2, y2) |
| **Güven skoru / eşiği** | Modelin bir kutudan ne kadar emin olduğu (0–1) / bunun altındaki kutuların atılması. Projede 0,25 |
| **NMS** | Aynı kişiye ait çakışan kutulardan en güvenilirini tutma. Projede IoU eşiği 0,3 |
| **IoU** | İki kutunun örtüşme oranı (0–1). ≥ 0,5 genelde "aynı nesne" |

## Ölçüm

| Terim | Açıklama |
|---|---|
| **Precision** | Yapılan tespitlerin ne kadarı gerçekten insan. Yüksekse az yanlış alarm |
| **Recall** | Gerçek insanların ne kadarı bulundu. Yüksekse az insan kaçıyor |
| **F1** | Precision ve recall'un dengeli ortalaması |
| **mAP50** | IoU 0,5'te precision–recall eğrisinin altındaki alan. Genel başarı ölçüsü |
| **Yanlış alarm / kare** | Karede ortalama kaç yanlış tespit |
| **Güven aralığı (bootstrap)** | Görüntüler yeniden örneklenerek hesaplanan belirsizlik aralığı. İki modelin farkının aralığı 0'ı içeriyorsa fark güvenilir sayılmaz |
| **Bileşik skor** | Her kümede mAP50, recall ve F1'in ortalaması; doğrulama ve test eşit ağırlıkla ortalanır |

## Veri

| Terim | Açıklama |
|---|---|
| **Eğitim / doğrulama (train / val)** | Modelin öğrendiği veri / ayar ve karşılaştırma için kullanılan, eğitimde görülmeyen veri |
| **Test kümesi** | Eğitimde hiç kullanılmayan bağımsız 50 görüntü (`test-seti`) |
| **Sızıntı** | Eğitim ve doğrulamanın aynı sahneden gelmesi; sonuçları yapay yükseltir |
| **Sentetik sis** | Temiz görüntüye yapay eklenen sis (Koschmieder: `I = J·t + A·(1−t)`; `t` iletim, `A` atmosfer ışığı) |

## Sis ve iyileştirme

| Terim | Açıklama |
|---|---|
| **Sis** | Görüntünün soluk ve gri olması, kontrastın düşmesi |
| **Karanlık kanal (`dark`)** | Her pikselde B, G, R'nin en küçüğünün yerel minimumu. Sis tabanı yükselttiği için sis ölçütü olarak kullanılır |
| **Sis düzeyi** | `dark` değerinden hafif / orta / yoğun (yalnızca etiket için) |
| **Fast DCP** | Karanlık kanal önseline dayalı hızlı sis giderme |
| **Histerezis** | Durum değişimini onaylamak için gereken ardışık kare sayısı (videoda 5) |
| **Kenar denetimi** | Giderme kenarları azaltırsa ham kareyi kullanan güvenlik kontrolü |
| **Adaptif mod** | Kareyi ölçüp sisliyse sis gideren isteğe bağlı mod (varsayılan kapalı) |

## Deney

| Terim | Açıklama |
|---|---|
| **Ablasyon** | Bir bileşeni çıkarıp ya da değiştirip etkisini ölçme |
| **Kabul kuralı** | Bir değişikliğin kabulü için önceden yazılan ölçüt (genel mAP50'de en az +0,03) |
| **Tohum (seed)** | Rastgeleliğin başlangıç değeri; aynı tohumla eğitim tekrarlanabilir |
| **E0 / E5** | Eski veri setindeki önceki deneyler ([`archive/`](../archive/experiments/README.md)) |
