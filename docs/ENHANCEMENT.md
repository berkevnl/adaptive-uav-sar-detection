# İyileştirme modülleri

Kod: [`scripts/imgproc/enhance.py`](../scripts/imgproc/enhance.py)

## Yöntemler
- **Fast DCP (sis):** karanlık kanal önseli. Karanlık kanal, atmosfer ışığı ve iletim haritası 1/4 ölçekte kestirilir, yönlendirilmiş filtreyle tam çözünürlüğe taşınır. Parametreler: `patch=15, omega=0.85, t0=0.1, radius=60, eps=1e-3, sub=4`.
- **LAB-CLAHE (düşük ışık):** 3×3 medyan filtre, ardından LAB uzayının L kanalına CLAHE. Parametreler: `median=3, clip=3.0, grid=4`.

> Eğitim verisinin yarısı bu parametrelerle üretildi. Parametreler değişirse veri yeniden üretilmeli ve modeller yeniden eğitilmelidir.

## Kalite
120 eğitim karosu üzerinde, temiz orijinale göre (yarısı SARD, yarısı HERIDAL):

| Girdi | PSNR (dB) | SSIM | Kişi kontrastı |
|---|---|---|---|
| Temiz (referans) | - | 1,000 | 0,395 |
| Sisli | 13,23 | 0,752 | 0,384 |
| Sisli + Fast DCP | 22,53 | 0,939 | 0,384 |
| Karanlık | 11,20 | 0,459 | 0,393 |
| Karanlık + LAB-CLAHE | 14,83 | 0,560 | 0,395 |

Parametreler görüntü ölçütleriyle seçildi. Kişi/arka plan kontrastında anlamlı bir artış görülmedi; yani iyileştirme görüntüyü temizler ama insanı daha belirgin yapmaz.

## Süre
Hedef: 640×640 karede ≤ 10 ms.

| Ortam | İş parçacığı | Fast DCP medyan (p95) | LAB-CLAHE medyan (p95) |
|---|---|---|---|
| Yerel CPU (Intel) | 32 | 8,32 ms (11,83) | 2,58 ms (3,69) |
| Yerel CPU | 1 | 7,62 ms (8,66) | 4,66 ms (5,04) |
| Colab CPU, 1. oturum | 2 | 17,5 ms | 11,8 ms |
| Colab CPU, 2. oturum | 2 | 8,8 ms | 10,3 ms |

Hedef yerel bilgisayarda medyanda sağlanıyor; Colab CPU'sunda güvenilir biçimde sağlanmıyor.
