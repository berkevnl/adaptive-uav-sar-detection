# Sözlük

> **Bu sayfa:** Projede geçen teknik terimlerin kısa açıklamaları. Diğer dokümanlarda terim ilk geçtiğinde buraya bakabilirsiniz.

---

## Görüntü ve tespit

| Terim | Açıklama |
|---|---|
| **Kare** | Tam bir görüntü ya da videodan alınan tek bir çerçeve. |
| **Karo** | Kareden kesilen 640×640 piksellik parça. Model karolar üzerinde çalışır. |
| **Dilimleme** | Büyük bir kareyi birbirine biraz bindirilmiş karolara bölme işlemi. Bindirme sayesinde sınırda kalan insanlar kaçmaz. |
| **Adım (stride)** | Karolar arasındaki kaydırma miktarı. Adım 512 ve karo 640 olduğunda %20 bindirme oluşur. |
| **Kutu (bounding box)** | Bir insanın etrafına çizilen dikdörtgen. Koordinatlar x1, y1, x2, y2 olarak verilir. |
| **Güven skoru** | Modelin bir kutudan ne kadar emin olduğu (0–1). |
| **Güven eşiği (conf)** | Bu değerin altındaki kutular gösterilmez. Projede 0,25. |
| **NMS (Non-Maximum Suppression)** | Aynı insana ait çakışan kutulardan en güvenilir olanı tutup diğerlerini eleme. Projede IoU eşiği 0,3. |
| **IoU (Intersection over Union)** | İki kutunun örtüşme oranı (0–1). 0,5 ve üzeri genelde "aynı nesne" sayılır. |

## Ölçüm metrikleri

| Terim | Açıklama |
|---|---|
| **Precision (kesinlik)** | Yapılan tespitlerin ne kadarı gerçekten insan. Yüksekse az yanlış alarm var. |
| **Recall (duyarlılık)** | Gerçekteki insanların ne kadarı bulundu. Yüksekse az insan kaçıyor. |
| **mAP50** | Tüm eşik değerleri boyunca precision–recall eğrisinin altındaki alanın ortalaması, IoU 0,5 için. Genel başarı ölçüsüdür. |
| **Yanlış alarm / kare** | Her karede ortalama kaç yanlış tespit olduğu. Operasyon için önemlidir. |
| **Operasyon noktası** | Güven eşiği 0,25 alındığında elde edilen recall, precision ve yanlış alarm değerleri. |
| **Tam kare ölçümü** | Karoları birleştirip tüm kare üzerinde yapılan ölçüm. |
| **Karo düzeyi ölçümü** | Tek tek karolar üzerinde yapılan ölçüm. Tam kare sonucuyla karşılaştırılamaz. |
| **Önyükleme güven aralığı** | Sonucun rastgeleliğini tahmin eden istatistiksel aralık. Aralık sıfırı kapsıyorsa fark güvenilir sayılmaz. |

## Veri ve bölme

| Terim | Açıklama |
|---|---|
| **Eğitim (train)** | Modelin öğrendiği veri. |
| **Doğrulama (val)** | Ayar seçimi için kullanılan, eğitimde görülmeyen veri. |
| **Holdout** | Hiç eğitilmemiş sahnelerden oluşan ek test kümesi. Sızıntıyı önlemek için kullanılır. |
| **Sızıntı** | Eğitim ve doğrulama verisinin aynı sahneden ya da aynı kareden gelmesi. Sonuçları yapay olarak yükseltir. |
| **Temiz karo** | Sis ya da karanlık uygulanmamış karo. |
| **Sentetik bozulma** | Temiz bir görüntüye yapay olarak sis ya da karanlık eklenmesi. |
| **Üretilmiş test kümesi** | Yapay zekâ aracıyla üretilip elle etiketlenmiş görüntüler. Gerçek veri değildir. |

## Bozulma türleri

| Terim | Açıklama |
|---|---|
| **Sis (haze)** | Görüntünün gri ve soluk olması, kontrastın düşmesi. Koschmieder modeliyle üretilir. |
| **Karanlık (low light)** | Gölgelerin koyulaşması ve gürültünün artması. Gama değeriyle karartılarak üretilir. |
| **Net** | Bozulma algılanmayan kare. |
| **Gama** | Parlaklığı doğrusal olmayan biçimde değiştiren katsayı. Projede karanlık simülasyonunda kullanılır. |

## İyileştirme yöntemleri

| Terim | Açıklama |
|---|---|
| **Fast DCP** | Karanlık kanal önseline dayalı sis giderme. Sisli görüntüleri netleştirmek için kullanılır. |
| **LAB-CLAHE** | LAB renk uzayında kontrastı yerel olarak artıran yöntem. Karanlık görüntüleri aydınlatmak için kullanılır. |
| **Adaptif mod** | Kareyi analiz edip sisse DCP, karanlıkta CLAHE uygulayan opsiyonel mod. |
| **Korumalı mod** | Ham ve iyileştirilmiş tespitlerden güven skoru toplamı yüksek olanı seçen deneysel mod. |
| **Füzyon** | Ham ve iyileştirilmiş tespitleri birleştiren deneysel mod. Eşleşen kutular ortalanır. |
| **Kenar denetimi** | İyileştirmenin kenarları azaltması durumunda ham kareyi kullanan güvenlik kontrolü. |
| **Histerezis** | Koşul değişimini onaylamak için gereken ardışık kare sayısı. Videoda 5. |

## Deney terimleri

| Terim | Açıklama |
|---|---|
| **E0** | Ana model. yolo26n, karma veri setiyle eğitildi. |
| **E5** | Yalnızca temiz karolarla eğitilen araştırma modeli. |
| **Ablasyon** | Bir bileşeni çıkarıp ya da değiştirip etkisini ölçme deneyi. |
| **Eşleştirilmiş ölçüm** | Yöntemlerin aynı kareler üzerinde karşılaştırılması. Farkları daha kesin gösterir. |
| **Karar kuralı** | Bir değişikliğin kabul edilmesi için önceden belirlenen ölçüt. Projede: genel mAP50 farkı en az 0,03. |
| **Seed** | Rastgele sayı üretecinin başlangıç değeri. Aynı seed ile eğitim tekrarlanabilir. |
| **Pilot** | Küçük ölçekli ön deney. Kesin sonuç değil, yönü göstermek için yapılır. |
