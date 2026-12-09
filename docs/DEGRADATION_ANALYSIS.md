# Bozulma analizi ve kural tabanlı iyileştirme seçimi

Kod: [`analyze.py`](../scripts/imgproc/analyze.py), [`select_enhancement.py`](../scripts/imgproc/select_enhancement.py), [`tune_thresholds.py`](../scripts/evaluation/tune_thresholds.py), [`robustness_sweep.py`](../scripts/evaluation/robustness_sweep.py). Testler: [`tests/test_degradation.py`](../tests/test_degradation.py).

Her kare için hafif ölçütlerle bozulma türü (net, sis, karanlık) belirlenir ve uygun iyileştirme seçilir. Yöntem öğrenme gerektirmez, her karar ölçütlere ve iki eşiğe bağlıdır.

## Akış
1. **Analiz** (`analyze`): kare 160×120'ye küçültülür, dört ölçüt çıkarılır (~1 ms).
2. **Kural**: tek karelik sınıf kararı.
3. **Histerezis**: sınıf, yeni sınıf **5 ardışık karede** görülmeden değişmez.
4. **İyileştirme**: sis ise Fast DCP, karanlık ise LAB-CLAHE, net ise işlem yok.
5. **Kenar denetimi**: iyileştirilmiş karenin Sobel kenar enerjisi hamdan düşükse ham kare kullanılır.

## Ölçütler
| Ölçüt | Hesap | Anlamı |
|---|---|---|
| `mean` | gri ortalama | genel parlaklık (tanılama için, kuralda kullanılmıyor) |
| `std` | gri standart sapma (RMS kontrast) | tanılama için, kuralda kullanılmıyor |
| `dark` | karanlık kanal haritasının (min(B,G,R), 5×5 aşındırma) **alt %5'lik dilimi** | sis. Gerçek sis her yere taban seviyesi ekler, harita hiçbir yerde koyulaşmaz |
| `low` | gri parlaklığın **alt %5'lik dilimi** | karanlık. Gama karartması gölgeleri siyaha ezer |

## Kural
```
dark >= 0,21   ->  sis
low  <= 0,06   ->  karanlık
aksi halde     ->  net
```
Sis önce kontrol edilir. Sis ile karanlığın aynı karede olması (karma bozulma) kapsam dışıdır.

## Eşiklerin seçimi
Doğrulama setindeki 242 temiz karodan üç sürüm üretildi: net (olduğu gibi), sentetik sis, sentetik karanlık (726 örnek). Veri setindeki `*_iyi` karolar iyileştirilmiş kayıtlı olduğundan analiz için yeniden üretildi. İki eşik ızgara aramayla seçildi, kaynak görüntülerin yarısında aranıp diğer yarısında test edildi.

| | Değer |
|---|---|
| Eşikler | `t_haze` 0,21 · `t_black` 0,06 |
| Dengeli doğruluk (tüm veri) | **%93,4** (hedef ≥ %90) |
| Görülmemiş yarıda | %92,2 |

| gerçek \ tahmin | net | sis | karanlık |
|---|---|---|---|
| net | 210 | 15 | 17 |
| sis | 0 | 242 | 0 |
| karanlık | 16 | 0 | 226 |

Sis hiç kaçmıyor, sis ile karanlık karışmıyor; hata net ile bozulmuş kareler arasında.

### Ölçütler nasıl seçildi
| Deneme | Sonuç |
|---|---|
| `dark` ortalaması + `mean` + `std` | %80,7. `std` işe yaramadı, ana hata karanlığın net sanılması |
| Karanlık için en koyu %1 (p1) | net↔karanlık %94,8, ama küçük siyah nesnelere duyarlı |
| p1 yerine **p5** | daha sağlam, genel %89,7 (sis↔net hatası öne çıktı) |
| Sis için ek `std` / `low` / `mean` koşulu | fark yok (%89,8–89,9) |
| Sis için karanlık kanal ortalaması yerine **haritanın p5'i** | sis↔net %91,7 → %96,9 |

## Dayanıklılık (sabit şiddetler)
Eşikler rastgele şiddetli bozulmayla seçildi; burada sabit şiddetlerle denendi (`docs/robustness.csv`). Doğru sınıflanan oran:

| Sis (t, A=0,9) | 0,9* | 0,8 | 0,7 | 0,6 | 0,5 | 0,4 | 0,3 | 0,2* |
|---|---|---|---|---|---|---|---|---|
| doğru | 0,18 | 0,82 | 1,00 | 1,00 | 1,00 | 1,00 | 1,00 | 1,00 |

| Karanlık (gama) | 1,2* | 1,5* | 2,0 | 2,5 | 3,0 | 3,5 | 4,0 | 5,0* |
|---|---|---|---|---|---|---|---|---|
| doğru | 0,29 | 0,61 | 0,76 | 0,86 | 0,94 | 0,97 | 0,98 | 1,00 |

(*) eğitim aralığının dışında (t = 0,3–0,8, gama 2–4). Net karelerde doğru sınıflama %86,8. Orta ve güçlü bozulmada dayanıklı; çok hafif bozulmalar kaçıyor (bu karelerde bozulma zaten az).

## Kenar enerjisi denetimi
İyileştirilmiş / ham kenar enerjisi oranı (242 kare):

| Durum | p5 | medyan | p95 | oran < 1 |
|---|---|---|---|---|
| sis + DCP | 1,34 | 1,91 | 3,27 | 0 |
| karanlık + CLAHE | 1,22 | 1,77 | 2,81 | 0 |
| net + DCP (yanlış alarm) | 0,97 | 1,09 | 1,43 | 28 |
| net + CLAHE (yanlış alarm) | 1,48 | 1,98 | 2,83 | 0 |

Gerçek sis ve karanlıkta denetim hiç tetiklenmez. Yanlış DCP'nin yaklaşık %12'sini yakalar, yanlış CLAHE'yi yakalamaz (CLAHE gürültüyü de büyütüp kenar enerjisini artırır). Eşik, öneri formuna uygun olarak 1,0.

## Sınırlılıklar
- **Sentetik ayar:** Eşikler kendi ürettiğimiz sentetik sis (Koschmieder, sabit t ve A) ve karartma (gama + gürültü) ile seçildi. Gerçek sis ve gece görüntüleri farklı davranabilir; gerçek veride doğrulanmadı. Hem gerçek bozulma hem insan etiketi içeren açık bir İHA seti bulunamadı.
- **Doğruluk iyimser:** Test, aynı bozulma üretecinin görülmemiş kaynak görüntülerine yapıldı.
- **Bölgeye bağlı hata:** Net karelerin hataları belirli HERIDAL bölgelerinde toplanıyor. SARD'da 132/132 net doğru. HERIDAL BLA bölgesinde 8/9 kare ve SB'de 7/31 kare sis sanılıyor; karolar soluk, gri tonlu, kısmen doğal pus içeriyor olabilir (etiket gürültüsü). BRS bölgesinde 17/35 kare karanlık sanılıyor: güneşli sahnede koyu çam ve derin gölge. Bu **gerçek bir hata**; `mean` ve `p95` ile ayrılamıyor, ayıran her kesim gerçek karanlığın %40–55'ini de kaçırtıyor. Etkisi H5'te ölçülecek (yanlışlıkla LAB-CLAHE uygulanan karolarda tespit değişimi).
- **Tek veri seti:** Eşikler HERIDAL ve SARD sahnelerinde ayarlı; başka kamera ve bölge için yeniden ayarlanmalı (`tune_thresholds.py`).
- **Geniş siyah nesneler** ve çok koyu net sahneler karanlık sanılabilir; parlak, düşük doygunluklu sahneler sis sanılabilir.

## Yeniden üretme
```
python scripts/evaluation/tune_thresholds.py --data <dataset> --out docs/thresholds.json
python scripts/evaluation/robustness_sweep.py --data <dataset> --thresholds docs/thresholds.json --out docs/robustness.csv
python -m unittest discover -s tests -v
```
Eşikler değişirse `select_enhancement.py` içindeki `THRESHOLDS` elle güncellenmelidir (kural orada ve `tune_thresholds.py` içinde aynıdır, bir test ikisinin aynı sonucu verdiğini denetler).
