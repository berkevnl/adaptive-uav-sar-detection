# İyileştirme modülleri

> **Bu sayfa:** Sis ve karanlık için kullanılan iyileştirme yöntemlerini, ölçümlerini ve ablasyon sonuçlarını anlatır.

## Kısaca

- **Fast DCP** sisi giderir, **LAB-CLAHE** karanlığı aydınlatır. Görüntüyü temizlerler.
- Ama insanı daha belirgin yapmazlar (kişi kontrastı değişmez).
- E0 ile yapılan ablasyonda ham model en iyi sonucu verdi. İyileştirme varsayılan değildir.

---

Kod: [`scripts/imgproc/enhance.py`](../scripts/imgproc/enhance.py)

**Özet:** Fast DCP ve LAB-CLAHE görüntüyü temizler ama insanı daha belirgin yapmaz. Ablasyonda ana modeli (E0) geçemedi. Ana sistem ham çıkarımdır; iyileştirme opsiyoneldir.

---

## Yöntemler

| Yöntem | Hedef | Adımlar | Parametreler |
|---|---|---|---|
| **Fast DCP** | Sis | Karanlık kanal önseli. Karanlık kanal, atmosfer ışığı ve iletim haritası 1/4 ölçekte kestirilir, yönlendirilmiş filtreyle tam çözünürlüğe taşınır | `patch=15, omega=0.85, t0=0.1, radius=60, eps=1e-3, sub=4` |
| **LAB-CLAHE** | Düşük ışık | 3×3 medyan filtre, ardından LAB uzayının L kanalında CLAHE | `median=3, clip=3.0, grid=4` |

> Eğitim verisinin yarısı bu parametrelerle üretildi. Parametreler değişirse veri yeniden üretilmeli ve modeller yeniden eğitilmelidir.

---

## Kalite

120 eğitim karosu üzerinde, temiz orijinale göre (yarısı SARD, yarısı HERIDAL):

| Girdi | PSNR (dB) | SSIM | Kişi kontrastı |
|---|---|---|---|
| Temiz (referans) | — | 1,000 | 0,395 |
| Sisli | 13,23 | 0,752 | 0,384 |
| Sisli + Fast DCP | **22,53** | **0,939** | 0,384 |
| Karanlık | 11,20 | 0,459 | 0,393 |
| Karanlık + LAB-CLAHE | 14,83 | 0,560 | 0,395 |

Parametreler görüntü ölçütleriyle seçildi. Kişi/arka plan kontrastında anlamlı artış yok: iyileştirme görüntüyü temizler, insanı daha belirgin yapmaz.

## Süre

Hedef: 640×640 karede ≤ 10 ms.

| Ortam | İş parçacığı | Fast DCP medyan (p95) | LAB-CLAHE medyan (p95) |
|---|---|---|---|
| Yerel CPU (Intel) | 32 | 8,32 ms (11,83) | 2,58 ms (3,69) |
| Yerel CPU | 1 | 7,62 ms (8,66) | 4,66 ms (5,04) |
| Colab CPU, 1. oturum | 2 | 17,5 ms | 11,8 ms |
| Colab CPU, 2. oturum | 2 | 8,8 ms | 10,3 ms |

Hedef yerel bilgisayarda medyanda sağlanıyor; Colab CPU'sunda güvenilir biçimde sağlanmıyor.

---

## Tespite katkı: ablasyon

**Ölçüm:** SARD doğrulama (300 kare) ve HERIDAL holdout (32 kare). Her kare üç koşulda: temiz, sentetik sis, sentetik karanlık. Metrik: mAP50 (tüm nokta AP). Tüm yöntemlerde aynı kareler kullanıldı.

### E0 (ana model)

| Yöntem | Temiz | Sis | Karanlık |
|---|---|---|---|
| **Ham (iyileştirme yok)** | **0,678** | **0,674** | **0,493** |
| Her karede Fast DCP | 0,650 | 0,650 | 0,472 |
| Her karede LAB-CLAHE | 0,618 | 0,628 | 0,476 |
| Adaptif (kural tabanlı seçim) | 0,677 | 0,651 | 0,472 |
| Korumalı (ham ile iyileştirilmişten yüksek skor) | 0,679 | 0,663 | 0,479 |
| Füzyon (ham ve iyileştirilmiş birleştirme) | 0,678 | 0,675 | 0,496 |

### E5 (temiz veriyle eğitilmiş)

| Yöntem | Temiz | Sis | Karanlık |
|---|---|---|---|
| Ham | 0,607 | 0,530 | 0,352 |
| Her karede Fast DCP | 0,542 | 0,560 | 0,313 |
| Her karede LAB-CLAHE | 0,527 | 0,510 | 0,313 |
| Adaptif | 0,606 | **0,560** | 0,314 |
| Adaptif + karanlıkta gürültü azaltma | 0,605 | 0,560 | 0,331 |
| Adaptif, güçlü sis eşiği | 0,608 | 0,564 | 0,314 |

### Okuma

- **E0'da iyileştirme ham modeli geçmedi.** Adaptif sisli karelerde 0,651 (ham 0,674), karanlıkta 0,472 (ham 0,493). Her karede DCP ve CLAHE temiz karelerde de zarar verdi.
- **Korumalı mod** ham modelin altında kaldı (sis 0,663, karanlık 0,479). Toplam skor ölçütü daha fazla kutuyu tercih ettiği için yanlış alarmı artırdı (sis: 2,34'ten 2,68'e).
- **Füzyon** teknik kabul kriterini geçti (sis +0,001, karanlık +0,003). Fark gürültü düzeyinde. Sisli yanlış alarm 2,34'ten 2,16'ya düştü; mAP'te belirgin kazanç yok.
- **E5'te adaptif** sisli karelerde +0,03 kazandırdı (0,530 → 0,560); kazancın çoğu SARD'da. E5 genel olarak E0'ın altında olduğu için ana model olamaz.

**Kabul kuralı:** İyileştirme, ham modeli genel mAP50'de en az 0,03 geçmedikçe varsayılan yapılmaz. Bu kriter hiçbir yöntemde sağlanmadı.

**Not:** Tek ölçüm, tek seed. Farklar 0,01–0,03 mertebesinde; tekrarlanabilirlikleri ayrıca doğrulanmadı.

---

## Üretilmiş test kümesi (pilot)

20 görüntü (10 sisli, 10 karanlık, 1920×1080). Yapay zekâ aracıyla üretilip elle etiketlendi. **Gerçek bir kayıt değildir**; gerçek sis ve gece verisinin yerini tutmaz. E0 ile dört yöntem aynı görüntüler üzerinde karşılaştırıldı ([COMPARISON.md](COMPARISON.md)).

Sonuç yönü ablasyonla tutarlı: sisli karelerde füzyon ham modelin üzerinde görünüyor (+0,035; tek karşılaştırmada güven aralığı sıfırı dışarıda bırakıyor). Karanlıkta ham model en iyi ya da eşit.

---

## Sınırlılıklar

- Parametreler görüntü kalitesi ölçütleriyle (PSNR, SSIM) sabitlendi; **tespit başarımına göre optimize edilmedi** ve komşu değerlerle sistematik bir karşılaştırma yapılmadı. Optimum olduğu iddia edilmez.
- İyileştirme görüntüyü temizler ama kişiyi daha belirgin yapmaz (kişi kontrastı sabit). Karanlıkta LAB-CLAHE zayıf kalır (PSNR +3,6 dB, SSIM 0,56).
- Ablasyon sentetik bozulmayla yapıldı. Fast DCP, sentetik sisin ters modeline dayanır; bu nedenle sentetik sisteki sonuçlar gerçek sisteki sonuçlardan daha iyi görünebilir. Gerçek sis verisi bu riski ölçmenin tek yoludur.
- Pilot kümede gerçek dağılım doğrulanmadı.
- Parametreler değişirse veri yeniden üretilip model yeniden eğitilmelidir; bu nedenle şimdilik sabit tutulmuştur.
- Hangi karenin hangi yöntemle işleneceği ayrı bir modülde belirlenir: [DEGRADATION_ANALYSIS.md](DEGRADATION_ANALYSIS.md).
