"""YOLOX-s-lite (TI edgeai-yolox) için model karşılaştırması eğitim yapılandırması.

Neden bu dosya var: Ultralytics YOLOX'u eğitemez; TI'nin edgeai-yolox çatalı gerekir.
Ayarlar, Ultralytics eğitimleriyle (train_experiment.py BASE_ARGS) mümkün olduğunca eşlenir:
  imgsz 640, 100 epoch, batch 16, seed 42, mozaik açık, son 10 epoch mozaiksiz (close_mosaic=10),
  ölçek 0.5-1.5, dönme/kesme yok, mixup yok, COCO önceden eğitilmiş ağırlıkla başlangıç.
Farklar (dokümanda belirtilir): YOLOX kendi tarifini kullanır (SGD, EMA, kosinüs öğrenme oranı);
erken durdurma (patience) yoktur, en iyi epoch AP50'ye göre seçilir.

Ortam değişkenleri: YOLOX_VERI (COCO klasörü), YOLOX_CIKTI (çıktı klasörü).
"""
import os

import torch.nn as nn
from yolox.exp import Exp as _Temel


class Exp(_Temel):
    def __init__(self):
        super().__init__()
        self.depth, self.width, self.act = 0.33, 0.50, "relu"  # TI yolox_s_ti_lite ile aynı
        self.exp_name = "yolox_s_lite"
        self.num_classes = 1
        self.data_dir = os.environ["YOLOX_VERI"]
        self.output_dir = os.environ["YOLOX_CIKTI"]
        self.input_size = self.test_size = (640, 640)
        self.multiscale_range = 0
        self.max_epoch, self.warmup_epochs, self.no_aug_epochs = 100, 3, 10
        self.eval_interval = 1
        self.enable_mixup = False
        self.mosaic_scale = (0.5, 1.5)
        self.degrees = self.shear = 0.0
        self.data_num_workers = 4
        self.seed = 42
        self.test_conf = 0.001  # mAP için düşük eşik (Ultralytics val ile aynı mantık)

    def get_model(self):
        from yolox.models import YOLOX, YOLOPAFPN, YOLOXHead

        def init_yolo(M):
            for m in M.modules():
                if isinstance(m, nn.BatchNorm2d):
                    m.eps, m.momentum = 1e-3, 0.03

        if getattr(self, "model", None) is None:
            ch = [256, 512, 1024]
            backbone = YOLOPAFPN(self.depth, self.width, in_channels=ch, act=self.act,
                                 conv_focus=True, split_max_pool_kernel=True)
            self.model = YOLOX(backbone, YOLOXHead(self.num_classes, self.width, in_channels=ch, act=self.act))
        self.model.apply(init_yolo)
        self.model.head.initialize_biases(1e-2)
        return self.model
