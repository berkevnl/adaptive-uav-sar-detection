# Model ağırlığı

> **Bu klasör:** Çıkarım için kullanılan YOLO ağırlığını içerir. Repoda yalnızca ana model (E0) bulunur.

## Dosyalar

| Dosya | Model | Repoda mı? | Ne için |
|---|---|---|---|
| `e0_best.pt` | E0 (yolo26n, karma veri) | **Evet** | Ana sistem. `run.py` bunu varsayılan olarak kullanır |

Diğer eğitim ağırlıkları (E5 ve deneyler) yerelde tutulur ve repoya eklenmez. Deneylerin sonuçları [archive/experiments/README.md](../archive/experiments/README.md) dosyasındadır.

## Kullanım

```bash
python run.py <kaynak>                              # varsayılan: weights/e0_best.pt
python run.py <kaynak> --weights <başka_model.pt>   # başka bir ağırlık
```

## Kaynak

`e0_best.pt`, E0 eğitiminin en iyi epoch'undan alınmıştır (`archive/experiments/E0_baseline/egitim/weights/best.pt` ile aynı dosya). Dosya yaklaşık 5,5 MB'dır.

## Notlar

- `.gitignore` dosyasında `*.pt` dışarıda bırakılır; bu klasörde yalnızca `e0_best.pt` bir istisna olarak izlenir.
- Başka bir ağırlığı repoya eklemek istenirse `.gitignore` içindeki istisna satırına yeni yol eklenmelidir.
