# Model ağırlığı

Çıkarım için kullanılan nihai model.

| Dosya | Model | Ne için |
|---|---|---|
| `yolo26n_final.pt` | YOLO26n, `yeni_dataset` ile eğitildi (en iyi epoch: 56) | Standart çalışma. `run.py` bunu varsayılan olarak kullanır |

Seçim gerekçesi ve dört modelin karşılaştırması: [`results/README.md`](../results/README.md). Eğitim ayarları: [`results/training/yolo26n/egitim/args.yaml`](../results/training/yolo26n/egitim/args.yaml).

```bash
python run.py <kaynak>                              # varsayılan: weights/yolo26n_final.pt
python run.py <kaynak> --weights <başka_model.pt>   # başka bir ağırlık
```

Diğer modellerin ağırlıkları (YOLOv11n, YOLOv8n, YOLOX-s-lite) repoya eklenmez; yeniden üretmek için eğitim betikleri ve ayarları `results/training/` ve `scripts/training/` altındadır. `.gitignore` içinde `*.pt` dışarıda bırakılır, yalnızca nihai ağırlık istisnadır.
