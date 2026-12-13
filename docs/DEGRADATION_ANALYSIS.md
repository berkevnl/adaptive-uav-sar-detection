# Bozulma analizi ve iyileştirme seçimi

> **Bu sayfa:** Bir karenin sis, karanlık ya da net olduğunun nasıl belirlendiğini, eşiklerin nasıl seçildiğini ve sınırlarını anlatır.

## Kısaca

- Kare 160×120'ye küçültülür, dört ölçüt hesaplanır (~1 ms).
- İki eşik kullanılır: sis için `dark ≥ 0,21`, karanlık için `low ≤ 0,06`. Diğer durumlar net sayılır.
- Doğruluk %93,4. Eşikler sentetik bozulmayla seçildi; gerçek veride henüz doğrulanmadı.

---

Her kareyi hafif ölçütlerle üç sınıftan birine ayırır: **net**, **sis** veya **karanlık**. Sınıfa göre iyileştirme seçilir. Yöntem öğrenme gerektirmez; her karar dört ölçüte ve iki eşiğe dayanır.

**Kod:** [`analyze.py`](../scripts/imgproc/analyze.py) · [`select_enhancement.py`](../scripts/imgproc/select_enhancement.py) · [`tune_thresholds.py`](../scripts/evaluation/tune_thresholds.py) · [`robustness_sweep.py`](../archive/scripts/evaluation/robustness_sweep.py) · **Testler:** [`tests/test_degradation.py`](../tests/test_degradation.py)

---

## İşleyiş

1. **Analiz:** Kare 160×120'ye küçültülür, dört ölçüt çıkarılır (~1 ms).
2. **Kural:** Tek karelik sınıf kararı.
3. **Histerezis:** Sınıf değişimi için yeni sınıf **5 ardışık karede** görülmelidir.
4. **İyileştirme:** Sis → Fast DCP, karanlık → LAB-CLAHE, net → işlem yok.
5. **Kenar denetimi:** İyileştirilmiş karenin Sobel kenar enerjisi hamdan düşükse ham kare kullanılır.

## Ölçütler

| Ölçüt | Hesap | Kullanım |
|---|---|---|
| `mean` | Gri ortalama | Tanılama (kuralda yok) |
| `std` | Gri standart sapma (RMS kontrast) | Tanılama (kuralda yok) |
| `dark` | Karanlık kanal haritasının (min(B,G,R), 5×5 aşındırma) **alt %5 dilimi** | Sis: gerçek sis her yere taban seviyesi ekler, harita hiçbir yerde koyulaşmaz |
| `low` | Gri parlaklığın **alt %5 dilimi** | Karanlık: gama karartması gölgeleri siyaha ezer |

## Kural

```
dark >= 0,21   →  sis
low  <= 0,06   →  karanlık
diğer          →  net
```

Sis önce kontrol edilir. Sis ve karanlığın aynı karede olduğu karma bozulma kapsam dışıdır.

## Eşik seçimi

Doğrulama setindeki 242 temiz kareden üç sürüm üretildi: net (olduğu gibi), sentetik sis ve sentetik karanlık (toplam 726 örnek). Veri setindeki `*_iyi` karolar iyileştirilmiş olarak kayıtlı olduğu için analiz amacıyla yeniden üretildi. İki eşik ızgara aramayla seçildi; kaynak görüntülerin yarısında arandı, diğer yarısında test edildi.

| | Değer |
|---|---|
| Eşikler | `t_haze` = 0,21 · `t_black` = 0,06 |
| Dengeli doğruluk (tüm veri) | **%93,4** (hedef ≥ %90) |
| Görülmemiş yarıda | %92,2 |

| Gerçek \ Tahmin | net | sis | karanlık |
|---|---|---|---|
| net | 210 | 15 | 17 |
| sis | 0 | 242 | 0 |
| karanlık | 16 | 0 | 226 |

Sis hiç kaçmıyor, sis ile karanlık karışmıyor. Hatalar net ile bozulmuş kareler arasında.

### Ölçütlerin seçimi

| Deneme | Sonuç |
|---|---|
| `dark` ortalaması + `mean` + `std` | %80,7. `std` işe yaramadı; ana hata karanlığın net sanılmasıydı |
| Karanlık için en koyu %1 (p1) | net↔karanlık %94,8, ama küçük siyah nesnelere duyarlı |
| p1 yerine **p5** | Daha sağlam; genel %89,7 (sis↔net hatası öne çıktı) |
| Sis için ek `std`, `low` ya da `mean` koşulu | Fark yok (%89,8–89,9) |
| Sis için karanlık kanal ortalaması yerine **haritanın p5'i** | sis↔net %91,7 → %96,9 |

## Dayanıklılık (sabit şiddet)

Eşikler rastgele şiddetli bozulmayla seçildi. Burada sabit şiddetlerle denendi ([`robustness.csv`](robustness.csv)). Doğru sınıflanan oran:

| Sis (t, A = 0,9) | 0,9* | 0,8 | 0,7 | 0,6 | 0,5 | 0,4 | 0,3 | 0,2* |
|---|---|---|---|---|---|---|---|---|
| Doğru | 0,18 | 0,82 | 1,00 | 1,00 | 1,00 | 1,00 | 1,00 | 1,00 |

| Karanlık (gama) | 1,2* | 1,5* | 2,0 | 2,5 | 3,0 | 3,5 | 4,0 | 5,0* |
|---|---|---|---|---|---|---|---|---|
| Doğru | 0,29 | 0,61 | 0,76 | 0,86 | 0,94 | 0,97 | 0,98 | 1,00 |

(\*) Eğitim aralığının dışında (t = 0,3–0,8, gama 2–4). Net karelerde doğru sınıflama %86,8.

Orta ve güçlü bozulmada dayanıklı. Çok hafif bozulmalar kaçıyor; bu karelerde bozulma zaten az.

## Kenar enerjisi denetimi

İyileştirilmiş / ham kenar enerjisi oranı (242 kare):

| Durum | p5 | Medyan | p95 | Oran < 1 |
|---|---|---|---|---|
| Sis + DCP | 1,34 | 1,91 | 3,27 | 0 |
| Karanlık + CLAHE | 1,22 | 1,77 | 2,81 | 0 |
| Net + DCP (yanlış alarm) | 0,97 | 1,09 | 1,43 | 28 |
| Net + CLAHE (yanlış alarm) | 1,48 | 1,98 | 2,83 | 0 |

Gerçek sis ve karanlıkta denetim hiç tetiklenmez. Yanlış DCP'nin yaklaşık %12'sini yakalar; yanlış CLAHE'yi yakalamaz (CLAHE gürültüyü de büyütüp kenar enerjisini artırır). Eşik 1,0.

## Sınırlılıklar

- **Sentetik ayar:** Eşikler kendi ürettiğimiz sentetik sis (Koschmieder, sabit t ve A) ve karartma (gama + gürültü) ile seçildi. Gerçek sis ve gece görüntüleri farklı davranabilir; gerçek veride doğrulanmadı. Hem gerçek bozulma hem insan etiketi içeren açık bir İHA seti bulunamadı.
- **İyimser doğruluk:** Test, aynı bozulma üretecinin görülmemiş kaynak görüntülerine uygulandı.
- **Bölgeye bağlı hata:** Net karelerdeki hatalar belirli HERIDAL bölgelerinde toplanıyor.
  - SARD: 132/132 net doğru.
  - HERIDAL BLA: 8/9 kare sis sanılıyor. Karolar soluk, gri tonlu, kısmen doğal pus içeriyor olabilir (etiket gürültüsü).
  - HERIDAL SB: 7/31 kare sis sanılıyor.
  - HERIDAL BRS: 17/35 kare karanlık sanılıyor (güneşli sahnede koyu çam ve derin gölge). Bu **gerçek bir hata**; `mean` ve `p95` ile ayrılamıyor, ayıran her kesim gerçek karanlığın %40–55'ini de kaçırıyor. Etkisi H5'te ölçülecek.
- **Tek veri seti:** Eşikler HERIDAL ve SARD sahnelerine göre ayarlı. Başka kamera ve bölge için yeniden ayarlanmalı.
- **Geniş siyah nesneler** ve çok koyu net sahneler karanlık sanılabilir; parlak, düşük doygunluklu sahneler sis sanılabilir.

## Yeniden üretme

```bash
python scripts/evaluation/tune_thresholds.py --data <dataset> --out docs/thresholds.json
python archive/scripts/evaluation/robustness_sweep.py --data <dataset> --thresholds docs/thresholds.json --out docs/robustness.csv
python -m unittest discover -s tests -v
```

Eşikler değişirse `select_enhancement.py` içindeki `THRESHOLDS` elle güncellenmelidir. Kural bu dosyada ve `tune_thresholds.py` içinde aynıdır; bir test ikisinin aynı sonucu verdiğini denetler.
