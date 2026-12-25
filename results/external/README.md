# Hazır modellerle karşılaştırma

> Nihai modelimizi, havadan insan tespiti için yayımlanmış hazır modellerle aynı test görüntülerinde ve aynı değerlendiriciyle ölçtük. Amaç, kendi eğitimimizin hazır bir ağırlık indirmeye göre ne kazandırdığını görmek.

> [!IMPORTANT]
> **En yüksek mAP50 bizim modelde: 0,698. En yakın hazır model 0,478.** Fark +0,220, %95 güven aralığı [+0,136, +0,306]. Hazır modeller için en iyi sonuç verdikleri ölçek kullanıldı. Üstünlük sisli görüntülerden geliyor; temiz görüntülerde AerialPerson modelleriyle fark kesin değil.

---

## 1. Ne karşılaştırıldı

| Model | Mimari | Parametre | Eğitim verisi | Lisans |
|---|---|---|---|---|
| **YOLO26n (bizim)** | YOLO26n | 2,53 M | SARD + HERIDAL, temiz + sentetik sis | Belirlenmedi |
| [AerialPerson-l](https://huggingface.co/alejp1998/AerialPerson-YOLO26) | YOLO26l | 26,18 M | HERIDAL, SARD, LADD, NOMAD | AGPL-3.0 |
| [AerialPerson-n](https://huggingface.co/alejp1998/AerialPerson-YOLO26) | YOLO26n | 2,50 M | HERIDAL, SARD, LADD, NOMAD | AGPL-3.0 |
| [yehort-n](https://huggingface.co/yehort/yolo11n-1280-sar-person-e3-real-plus-10pct-synth) | YOLO11n | 2,60 M | VisDrone, SeaDronesSee, yaklaşık %10 sentetik | Yalnızca araştırma |
| [cvit](https://github.com/AntonioDantas/cvit) | YOLO11x | 56,87 M | Sentetik: gerçek afet görüntülerine yerleştirilmiş insanlar | Belirtilmemiş |

```
Test        50 gerçek İHA görüntüsü, 196 insan, 10 insansız görüntü · HERIDAL + WiSARD · sentetik sis
Ölçüm       Hepsi aynı kodla: 640 karo, adım 512, NMS IoU 0,3, eşleşme IoU 0,5, güven 0,25, mAP için 0,001
Ölçek       Her model 1,00, 0,75 ve 0,50 ölçekte ölçüldü
yehort-n    1280 girdiyle eğitilmiş; hem 640 hem 1280 girdiyle denendi
```

Neden üç ölçek: Hazır modeller farklı insan boyutlarıyla eğitilmiş olabilir. Yalnızca özgün boyutta ölçmek onlara haksızlık olurdu. Aşağıda aksi yazmadıkça her model **kendi en iyi ölçeğindedir**.

Test kümesinin ayrıntısı: [`scripts/data/README.md`](../../scripts/data/README.md#test-kümesi).

---

## 2. Genel sonuç

![Genel mAP50](genel_map50.png)

| Model | Ölçek | mAP50 [%95 GA] | Recall | Precision | F1 | Yanlış alarm / görüntü | Bizim modelin farkı [%95 GA] |
|---|---|---|---|---|---|---|---|
| **YOLO26n (bizim)** | 1,00 | **0,698** [0,622–0,776] | **0,760** | 0,613 | **0,679** | 1,88 | |
| AerialPerson-l | 0,50 | 0,478 [0,389–0,575] | 0,520 | 0,520 | 0,520 | 1,88 | +0,220 [+0,136, +0,306] |
| AerialPerson-n | 0,50 | 0,434 [0,347–0,534] | 0,454 | 0,511 | 0,481 | 1,70 | +0,264 [+0,161, +0,359] |
| yehort-n (1280) | 0,50 | 0,414 [0,312–0,528] | 0,408 | **0,625** | 0,494 | 0,96 | +0,284 [+0,192, +0,370] |
| yehort-n (640) | 0,75 | 0,319 [0,205–0,442] | 0,286 | 0,577 | 0,382 | **0,82** | +0,379 [+0,276, +0,475] |
| cvit | 0,50 | 0,164 [0,091–0,250] | 0,204 | 0,268 | 0,232 | 2,18 | +0,534 [+0,438, +0,617] |

Fark aralıklarının hiçbiri 0'ı içermiyor. Aralıklar, aynı yeniden örneklenmiş görüntülerle, eşli bootstrap 2000 turla hesaplandı.

AerialPerson-l'nin parametresi bizimkinin yaklaşık 10 katı, cvit'inki 22 katı. Bu testte modelin büyüklüğü, göreve uygun eğitimin yerini tutmadı.

### Bulunan insan ve yanlış alarm

![Recall ve yanlış alarm](recall_yanlis_alarm.png)

AerialPerson-l ile yanlış alarm aynı, görüntü başına 1,88. Buna karşılık bizim model 196 insanın 149'unu, AerialPerson-l 102'sini buluyor: 47 insan daha fazla.

yehort-n daha az yanlış alarm veriyor, ama insanların yarısından fazlasını kaçırıyor. Kurtarmada kaçırılan insan, yanlış alarmdan pahalıdır.

---

## 3. Sis düzeyine göre

![Sis düzeyine göre mAP50](sis_duzeyi_map50.png)

| Model | Temiz | Hafif sis | Orta sis | Yoğun sis | Sisli, toplam |
|---|---|---|---|---|---|
| **YOLO26n (bizim)** | **0,679** | **0,756** | **0,625** | **0,804** | **0,714** |
| AerialPerson-l | 0,636 | 0,527 | 0,403 | 0,414 | 0,437 |
| AerialPerson-n | 0,619 | 0,471 | 0,316 | 0,416 | 0,378 |
| yehort-n (1280) | 0,555 | 0,388 | 0,431 | 0,422 | 0,392 |
| yehort-n (640) | 0,466 | 0,467 | 0,391 | 0,164 | 0,328 |
| cvit | 0,248 | 0,239 | 0,133 | 0,104 | 0,148 |

En yakın iki rakibe göre fark:

| Rakip | Temiz, 10 görüntü | Sisli, 30 görüntü |
|---|---|---|
| AerialPerson-l | +0,043 [−0,067, +0,127] | **+0,278** [+0,172, +0,373] |
| AerialPerson-n | +0,060 [−0,085, +0,168] | **+0,336** [+0,217, +0,440] |

Temiz görüntülerde aralık 0'ı içeriyor: bu iki modelle fark kesin değil. Sisli görüntülerde fark büyük ve kesin. Sonuç, sisli eğitim verisinin işe yaradığı görüşüyle uyumlu; tek başına kanıtı değil, çünkü modellerin eğitim verisi ve ayarları başka yönlerden de farklı.

Düzeyler farklı sahnelerden oluşur ve her birinde 8–11 görüntü vardır. Bir modelin düzeyler arasındaki iniş çıkışı tek başına sisin etkisini göstermez; aynı düzeydeki modeller karşılaştırılmalıdır.

---

## 4. Ölçek denetimi

mAP50, üç ölçekte:

| Model | 1,00 | 0,75 | 0,50 |
|---|---|---|---|
| **YOLO26n (bizim)** | **0,698** | 0,656 | 0,640 |
| AerialPerson-l | 0,288 | 0,418 | **0,478** |
| AerialPerson-n | 0,197 | 0,279 | **0,434** |
| yehort-n (1280) | 0,153 | 0,281 | **0,414** |
| yehort-n (640) | 0,230 | **0,319** | 0,307 |
| cvit | 0,046 | 0,080 | **0,164** |

Hazır modellerin hepsi küçültülmüş görüntüde daha iyi. Bizim modelin en düşük sonucu bile (0,640), hazır modellerin en yüksek sonucunun (0,478) üzerinde. Yani sıralama ölçek seçimine bağlı değil.

---

## 5. Sınırlar

> [!WARNING]
> **Koşullar bizim modelin lehine.** Modelimiz aynı tür sentetik sisle ve test görüntülerinin çoğunun kaynağı olan HERIDAL'la eğitildi. Model kartlarında hazır modellerin sisle eğitildiğine dair bir bilgi yok; yehort-n ve cvit HERIDAL'la da eğitilmemiş. Doğru ifade "her ortamda daha iyi" değil, "bu projenin koşullarında daha iyi" olur.

- **Gerçek sisli test kümesi yok.** Gerçek siste çekilmiş, insan içeren ve eğitim kaynaklarından tamamen bağımsız bir İHA görüntü kümesi aradık; taradığımız kaynaklarda uygun bir küme bulamadık ve kendimiz de oluşturamadık. Bunun yerine, modelimizin eğitiminde kullanılmamış gerçek görüntülere farklı yoğunluklarda sentetik sis ekleyip karma bir test kümesi hazırladık ve bütün modelleri bu kümede çalıştırdık. Sonuçlar bu yüzden gerçek sisteki başarımı ölçmez.
- Test görüntüleri eğitimde yoktur, ama küme tamamen bağımsız değildir: çoğu, eğitimde de kullanılan HERIDAL veri setinin başka görüntüleridir.
- 50 görüntü azdır, güven aralıkları geniştir.
- Test kümesi daha önce kendi dört modelimiz arasından seçim yaparken de kullanıldı. Bizim sonucumuz bu yüzden biraz iyimser olabilir.
- En iyi ölçek test sonucuna bakılarak seçildi. Bu, hazır modellerin lehinedir.
- Güven eşiği her modelde 0,25'tir, modele göre ayarlanmadı. mAP50 bu seçimden etkilenmez; recall, precision, F1 ve yanlış alarm etkilenir.
- AerialPerson da HERIDAL ile eğitildi. Test görüntülerimizi eğitimde görüp görmediği bilinmiyor; gördüyse sonucu olduğundan iyi çıkmıştır.
- Precision burada 0,613 ve yanlış alarm 1,88; [`results/README.md`](../README.md) içinde 0,616 ve 1,86. İki ölçüm arasındaki fark, 50 görüntüde tek bir fazla kutudur.

---

## Dosyalar

```
kareler/         Kare başına skorlar ve eşleşmeler
olcumler.json    Özet sayılar ve güven aralıkları
*.png            Grafikler
```

Betikler [`scripts/evaluation/`](../../scripts/README.md#evaluation) altındadır: `external_models.py` ölçer, GPU önerilir; `external_charts.py` özet sayıları ve grafikleri üretir.

Yeniden üretme, proje kökünden:

```bash
python scripts/evaluation/external_models.py --data <test-seti> --weights <hazır ağırlık klasörü>
python scripts/evaluation/external_charts.py
```

Hazır modellerin ağırlıkları kendi lisanslarına tabidir ve repoya girmez; yukarıdaki bağlantılardan indirilir. `external_models.py` içindeki dosya adlarıyla kaydedilmelidir.
