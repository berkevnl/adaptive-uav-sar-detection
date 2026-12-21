"""Normalized Gaussian Wasserstein Distance (NWD) kutu kaybı, Ultralytics BboxLoss'a yama olarak uygulanır.

Wang ve ark. 2021, "A Normalized Gaussian Wasserstein Distance for Tiny Object Detection". Kutular 2B Gauss olarak
modellenir; iki Gauss arasındaki Wasserstein mesafesi kutu boyutundan bağımsız, küçük kutularda IoU'dan daha
yumuşak bir ölçüt verir. Kayıp: (1 - w) * (1 - CIoU) + w * (1 - NWD). Mesafe piksel cinsinden hesaplanır.
"""
import torch
from ultralytics.utils import loss as L
from ultralytics.utils.metrics import bbox_iou
from ultralytics.utils.tal import bbox2dist

C = 12.8   # normalleştirme sabiti, piksel; makaledeki varsayılan
W = 0.5    # NWD payı


def nwd(b1, b2, c=C):
    """İki xyxy kutu kümesi (piksel) için NWD, eleman eleman."""
    cx1, cy1 = (b1[:, 0] + b1[:, 2]) / 2, (b1[:, 1] + b1[:, 3]) / 2
    cx2, cy2 = (b2[:, 0] + b2[:, 2]) / 2, (b2[:, 1] + b2[:, 3]) / 2
    w1, h1, w2, h2 = b1[:, 2] - b1[:, 0], b1[:, 3] - b1[:, 1], b2[:, 2] - b2[:, 0], b2[:, 3] - b2[:, 1]
    w2sq = (cx1 - cx2) ** 2 + (cy1 - cy2) ** 2 + ((w1 - w2) ** 2 + (h1 - h2) ** 2) / 4
    return torch.exp(-torch.sqrt(w2sq + 1e-7) / c)


def forward(self, pred_dist, pred_bboxes, anchor_points, target_bboxes, target_scores, target_scores_sum,
            fg_mask, imgsz, stride):
    fg = fg_mask.nonzero(as_tuple=True)
    weight = target_scores[fg].sum(-1, keepdim=True)
    iou = bbox_iou(pred_bboxes[fg], target_bboxes[fg], xywh=False, CIoU=True)
    scale = stride.reshape(-1, 1)[fg[1]]                      # (n, 1) anchor adımı: harita birimi -> piksel
    d = nwd(pred_bboxes[fg] * scale, target_bboxes[fg] * scale)
    loss_iou = (((1.0 - W) * (1.0 - iou) + W * (1.0 - d).unsqueeze(-1)) * weight).sum() / target_scores_sum
    if self.dfl_loss:
        target_ltrb = bbox2dist(anchor_points, target_bboxes, self.dfl_loss.reg_max - 1)
        loss_dfl = self.dfl_loss(pred_dist[fg].view(-1, self.dfl_loss.reg_max), target_ltrb[fg]) * weight
    else:
        target_ltrb = bbox2dist(anchor_points, target_bboxes) * stride
        target_ltrb[..., 0::2] /= imgsz[1]
        target_ltrb[..., 1::2] /= imgsz[0]
        pd = pred_dist * stride
        pd[..., 0::2] /= imgsz[1]
        pd[..., 1::2] /= imgsz[0]
        loss_dfl = torch.nn.functional.l1_loss(pd[fg], target_ltrb[fg], reduction="none").mean(-1, keepdim=True) * weight
    return loss_iou, loss_dfl.sum() / target_scores_sum


def apply():
    L.BboxLoss.forward = forward
