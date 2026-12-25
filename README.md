# Sisli İHA Görüntülerinde Kazazede Tespiti

![Model](https://img.shields.io/badge/model-AeroHumaze%20(YOLO26n)-2e8b57) ![Test recall, farklı sis](https://img.shields.io/badge/test%20recall%20(farkl%C4%B1%20sis)-0.61-2f6db5) ![Test mAP50, farklı sis](https://img.shields.io/badge/test%20mAP50%20(farkl%C4%B1%20sis)-0.57-2f6db5) ![Python](https://img.shields.io/badge/python-3.9%2B-1f3a5f)

Samsun Üniversitesi · Yazılım Mühendisliği · YZM209 Sayısal Görüntü İşleme (2026–2027 Güz)

> Sis ve pus altında çekilmiş İHA görüntülerinde küçük insanları, yani kazazedeleri bulan bir sistem. Dört model aynı veriyle eğitilip karşılaştırıldı; seçilen YOLO26n modeline AeroHumaze adı verildi.

- Model: **AeroHumaze**, YOLO26n mimarisinin bu proje için eğittiğimiz sürümüdür. Ad; *aero* (havadan), *human* (insan) ve *haze* (pus) kelimelerinden gelir. Tek sınıf (`human`). Görüntü 640×640 parçalara bölünerek taranır.
- Veri: Görüntüler bize ait değil. Hazır veri setlerinden (HERIDAL, SARD) uygun kareleri ayıkladık, bir bölümüne sentetik sis ekledik ve temiz ile sisli karolardan oluşan karma bir eğitim seti hazırladık.
- Standart çalışma: Ham görüntü üzerinde tespit. Sis giderme isteğe bağlıdır ve varsayılan olarak kapalıdır.
- Kapsam: Yalnızca görünür bant ve sis. Termal görüntü ve hareket bulanıklığı kapsam dışıdır.

---

## Çalışma mantığı

![Çalışma şeması](docs/img/sema.svg)

---

## Örnek çıktılar

Gerçek İHA görüntüleri, sentetik sis: hafif, orta, yoğun. Her sis düzeyinden doğal sırayla ilk insanlı test görüntüsü alındı, elle seçilmedi.

| Temiz | Hafif sis |
|---|---|
| ![Temiz](docs/img/ornekler/temiz.jpg) | ![Hafif](docs/img/ornekler/hafif.jpg) |
| Gerçek insan sayısı: 5<br>Modelin tespit ettiği: 6 | Gerçek insan sayısı: 2<br>Modelin tespit ettiği: 4 |

| Orta sis | Yoğun sis |
|---|---|
| ![Orta](docs/img/ornekler/orta.jpg) | ![Yoğun](docs/img/ornekler/yogun.jpg) |
| Gerçek insan sayısı: 18<br>Modelin tespit ettiği: 19 | Gerçek insan sayısı: 3<br>Modelin tespit ettiği: 6 |

> [!NOTE]
> Modelin fazla kutu çizdiği görüntüler de var. Sayılar aşağıdaki test sonuçlarıyla uyumlu: yüksek recall, orta precision.

---

## Sonuç

Dört model, aynı veriyle ve aynı değerlendiriciyle ölçüldü.

| Model | Doğrulama mAP50 | Doğrulama recall | Test mAP50 | Test recall | Bileşik skor |
|---|---|---|---|---|---|
| **YOLO26n (seçilen, AeroHumaze)** | 0,753 | **0,759** | **0,698** | 0,760 | **0,730** |
| YOLOv8n | **0,779** | 0,741 | 0,668 | 0,694 | 0,715 |
| YOLOX-s-lite | 0,756 | **0,759** | 0,682 | 0,735 | 0,712 |
| YOLOv11n | 0,755 | 0,747 | 0,628 | **0,776** | 0,705 |

- Doğrulama: 550 karo, eğitimle aynı dağılım. Test: 50 gerçek İHA görüntüsü, eğitimde hiç kullanılmadı, hafif / orta / yoğun sentetik sis.
- Fark istatistiksel olarak anlamlı değil. YOLO26n, doğrulama ile test arasında en tutarlı model olduğu için seçildi. Ayrıntı, güven aralıkları ve seçim kuralı: [`results/README.md`](results/README.md).

### Hazır modellerle karşılaştırma

AeroHumaze, havadan insan tespiti için yayımlanmış hazır modellerle de karşılaştırıldı. Eğitimde gördüğü sis modele avantaj sağlamasın diye, aynı 50 görüntünün sisi başka bir üretimle yeniden eklendi. Bu yüzden buradaki sayılar yukarıdaki tablodan düşüktür. Hazır modeller en iyi sonuç verdikleri ölçekte değerlendirildi.

![Hazır modellerle mAP50 karşılaştırması](results/external/genel_map50.png)

- mAP50: AeroHumaze 0,571, en yakın hazır model AerialPerson-l 0,481. Fark +0,090 [+0,011, +0,169], köşeli parantez %95 güven aralığı.
- AeroHumaze 196 insanın 120'sini, AerialPerson-l 95'ini buldu. Görüntü başına yanlış alarm 1,52'ye karşı 1,32.
- Hafif ve orta siste AeroHumaze önde; yoğun siste AerialPerson-n öne geçiyor. Eğitimdekiyle aynı siste AeroHumaze 0,698 alıyordu: başarımın bir kısmı sis türüne bağlı. Ayrıntı: [`results/external/README.md`](results/external/README.md).

---

## Hızlı başlangıç

```bash
pip install -r requirements.txt        # Python 3.9+, GPU için PyTorch'u CUDA sürümüyle kurun
python run.py ornek.jpg                # görüntü, klasör ya da video
```

Ağırlık `results/training/yolo26n/weights/yolo26n_final.pt` repoda hazırdır. Çıktılar `out/<tarih_saat>/` altına yazılır: kutulu ve etiketli görüntü, `detections.csv`, `ozet.txt`.

| Seçenek | Varsayılan | Anlamı |
|---|---|---|
| `--weights <yol>` | `results/training/yolo26n/weights/yolo26n_final.pt` | Başka bir ağırlık |
| `--enhance` | `none` | `none`: ham görüntü. `adaptive`: sisliyse sis giderme |
| `--conf <değer>` | `0.25` | Güven eşiği. 0,25 kurtarma modu: kaçan insan en az. 0,40 dengeli mod: yanlış alarm yaklaşık %30 daha az, recall biraz düşer |
| `--device <cihaz>` | otomatik | `0` GPU, ya da `cpu` |

Ham ve iyileştirilmiş çıkarımı yan yana görmek için:

```bash
python scripts/evaluation/side_by_side.py --source <görüntü klasörü> --labels <etiket klasörü>
```

Testler: `python -m unittest discover -s tests`

---

## Proje yapısı

```
run.py              Tek komutla çalıştırma
scripts/            Tüm betikler
results/            Model karşılaştırmaları, eğitim kayıtları ve nihai ağırlık
docs/               Özgünlük, şema, örnek görseller
tests/              Birim testleri
archive/            Önceki deneyler
```

---

## Dokümanlar

| Doküman | İçerik |
|---|---|
| [results/README.md](results/README.md) | Dört modelin doğrulama ve test sonuçları, nihai model seçimi |
| [results/external/README.md](results/external/README.md) | Hazır modellerle karşılaştırma |
| [scripts/README.md](scripts/README.md) | Betikler ve çalışma hattı |
| [scripts/data/README.md](scripts/data/README.md) | Eğitim veri seti ve test kümesi |
| [docs/ORIGINALITY.md](docs/ORIGINALITY.md) | Projeye özgü katkılar |

---

## Sınırlılıklar

- Gerçek siste çekilmiş, insan içeren ve tamamen bağımsız bir İHA görüntü kümesi bulamadık ve oluşturamadık. Bunun yerine, eğitimde kullanılmamış gerçek görüntülere farklı yoğunluklarda sentetik sis (Koschmieder) ekleyip karma bir test kümesi hazırladık; modeller bu kümede ölçüldü. Sonuçlar gerçek sisteki başarımı ölçmez.
- AeroHumaze, eğitimde gördüğü sis türüne kısmen bağımlı: aynı görüntülere farklı üretilmiş sis eklenince test mAP50'si 0,698'den 0,571'e düştü.
- Test kümesi 50 görüntüden oluşur, güven aralıkları geniştir. Görüntülerin çoğu, eğitimde de kullanılan HERIDAL veri setinin başka görüntüleridir.
- Sis giderme, sabit ya da sis düzeyine göre ayarlanmış haliyle, testte ham modeli geçemedi. Bu yüzden kapalıdır; iyileştirme güven eşiği ayarında aranır. Ayrıntı: [results/README.md](results/README.md#sis-giderme-ve-güven-eşiği)
- Dört model istatistiksel olarak ayırt edilemiyor. Seçim bir eşitlik bozucu kuralla yapıldı ve kural sonuçlar görüldükten sonra belirlendi.
- Veri küçük ve tek sınıf. Model dikey, kuşbakışı görüntülere göre eğitildi. Farklı yükseklik, kamera ya da bölgede performans düşebilir.
- Tespit sayısı doğruluk değildir; kritik kararlar için insan kontrolü gerekir.

## Veri ve lisans

Veri setleri repoda yoktur. Farklı sisli test kümesi `foggy-test-dataset` ayrıca indirilebilir: [Foggy Test Dataset v1.0](https://github.com/berkevnl/adaptive-uav-sar-detection/releases/tag/dataset-v1.0) (686 MB). HERIDAL CC BY 3.0, SARD CC BY 4.0, WiSARD MIT lisansına tabidir. Kaynaklar ve atıflar: [`scripts/data/README.md`](scripts/data/README.md). Proje lisansı henüz belirlenmedi.
