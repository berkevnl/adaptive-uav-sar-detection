# Sisli İHA Görüntülerinde Kazazede Tespiti

![Model](https://img.shields.io/badge/model-YOLO26n-2e8b57) ![Test recall](https://img.shields.io/badge/test%20recall-0.76-2f6db5) ![Test mAP50](https://img.shields.io/badge/test%20mAP50-0.70-2f6db5) ![Python](https://img.shields.io/badge/python-3.9%2B-1f3a5f)

Samsun Üniversitesi · Yazılım Mühendisliği · YZM209 Sayısal Görüntü İşleme (2026–2027 Güz)

> Sis ve pus altında çekilmiş İHA görüntülerinde küçük insanları (kazazede) bulan bir sistem. Dört model aynı veriyle eğitilip karşılaştırıldı; **YOLO26n** seçildi.

- **Model:** YOLO26n, tek sınıf (`human`). Görüntü 640×640 parçalara bölünerek taranır.
- **Standart çalışma:** Ham görüntü üzerinde tespit. Sis giderme isteğe bağlıdır ve varsayılan olarak kapalıdır.
- **Kapsam:** Yalnızca görünür bant (RGB) ve sis. Termal görüntü ve hareket bulanıklığı kapsam dışıdır.

---

## Çalışma mantığı

![Çalışma şeması](docs/img/sema.svg)

---

## Örnek çıktılar

Gerçek İHA görüntüleri, **sentetik sis** (hafif, orta, yoğun). Her sis düzeyinden doğal sırayla ilk insanlı test görüntüsü alındı (elle seçilmedi).

| Temiz | Hafif sis |
|---|---|
| ![Temiz](docs/img/ornekler/temiz.jpg) | ![Hafif](docs/img/ornekler/hafif.jpg) |
| **Gerçek insan sayısı:** 5<br>**Modelin tespit ettiği:** 6 | **Gerçek insan sayısı:** 2<br>**Modelin tespit ettiği:** 4 |

| Orta sis | Yoğun sis |
|---|---|
| ![Orta](docs/img/ornekler/orta.jpg) | ![Yoğun](docs/img/ornekler/yogun.jpg) |
| **Gerçek insan sayısı:** 18<br>**Modelin tespit ettiği:** 19 | **Gerçek insan sayısı:** 3<br>**Modelin tespit ettiği:** 6 |

> [!NOTE]
> Modelin fazla kutu çizdiği görüntüler de var (örneğin yanlış alarm ve iç içe kutular). Sayılar aşağıdaki test sonuçlarıyla uyumlu: yüksek recall, orta precision.

---

## Sonuç

Dört model, aynı veriyle ve aynı değerlendiriciyle ölçüldü.

| Model | Doğrulama mAP50 | Doğrulama recall | Test mAP50 | Test recall | Bileşik skor |
|---|---|---|---|---|---|
| **YOLO26n (seçilen)** | 0,753 | **0,759** | **0,698** | 0,760 | **0,730** |
| YOLOv8n | **0,779** | 0,741 | 0,668 | 0,694 | 0,715 |
| YOLOX-s-lite | 0,756 | **0,759** | 0,682 | 0,735 | 0,712 |
| YOLOv11n | 0,755 | 0,747 | 0,628 | **0,776** | 0,705 |

- **Doğrulama:** 550 karo (eğitimle aynı dağılım). **Test:** 50 gerçek İHA görüntüsü, eğitimde hiç kullanılmadı, hafif / orta / yoğun sentetik sis.
- **Fark istatistiksel olarak anlamlı değil.** YOLO26n, doğrulama ile test arasında en tutarlı model olduğu için seçildi. Ayrıntı, güven aralıkları ve seçim kuralı: [`results/README.md`](results/README.md).

---

## Hızlı başlangıç

```bash
pip install -r requirements.txt        # Python 3.9+, GPU için PyTorch'u CUDA sürümüyle kurun
python run.py ornek.jpg                # tek görüntü  (klasör ve video da olur)
```

Ağırlık (`weights/yolo26n_final.pt`) repoda hazırdır. Çıktılar `out/<tarih_saat>/` altına yazılır: kutulu ve etiketli görüntü, `detections.csv`, `ozet.txt`.

| Seçenek | Varsayılan | Anlamı |
|---|---|---|
| `--weights <yol>` | `weights/yolo26n_final.pt` | Başka bir ağırlık |
| `--enhance` | `none` | `none`: ham görüntü. `adaptive`: sisliyse sis giderme (isteğe bağlı) |
| `--conf <değer>` | `0.25` | Güven eşiği. Düşürmek kaçan insanı azaltır, yanlış alarmı artırır |
| `--device <cihaz>` | otomatik | `0` (GPU) ya da `cpu` |

**Ham ve iyileştirilmiş çıkarımı yan yana görmek için:**

```bash
python scripts/evaluation/side_by_side.py --source <görüntü klasörü> --labels <etiket klasörü>
```

**Testler:** `python -m unittest discover -s tests`

---

## Proje yapısı

```
run.py              Tek komutla çalıştırma
weights/            Nihai model ağırlığı
scripts/            Tüm betikler (hat, eğitim, değerlendirme, görüntü işleme, veri)
results/            Model karşılaştırması: tablolar, ham çıktılar, eğitim kayıtları
docs/               Özgünlük, sözlük, şema
tests/              Birim testleri
archive/            Önceki deneyler (eski veri seti)
```

---

## Dokümanlar

| Doküman | İçerik |
|---|---|
| [results/README.md](results/README.md) | Dört modelin doğrulama ve test sonuçları, nihai model seçimi |
| [scripts/README.md](scripts/README.md) | Betikler ve çalışma hattı |
| [scripts/data/README.md](scripts/data/README.md) | Eğitim veri seti ve test kümesi |
| [docs/ORIGINALITY.md](docs/ORIGINALITY.md) | Projeye özgü katkılar |
| [docs/SOZLUK.md](docs/SOZLUK.md) | Terimler (mAP50, recall, NMS…) |
| [weights/README.md](weights/README.md) | Nihai model |

---

## Sınırlılıklar

- Sis **sentetiktir** (Koschmieder modeli); gerçek sisteki başarımı ölçmez. Test kümesi 50 görüntüden oluşur, güven aralıkları geniştir.
- Dört model istatistiksel olarak ayırt edilemiyor; seçim bir eşitlik bozucu kuralla yapıldı (kural sonuçlar görüldükten sonra belirlendi).
- Veri küçük ve tek sınıf; model dikey (kuşbakışı) görüntülere göre eğitildi. Farklı yükseklik, kamera ya da bölgede performans düşebilir.
- Tespit sayısı doğruluk değildir; kritik kararlar için insan kontrolü gerekir.

## Veri ve lisans

Veri setleri repoda yoktur. HERIDAL (CC BY 3.0) ve SARD kendi lisanslarına, WiSARD MIT lisansına tabidir. Kaynaklar ve atıflar: [`scripts/data/README.md`](scripts/data/README.md). Proje lisansı henüz belirlenmedi.
