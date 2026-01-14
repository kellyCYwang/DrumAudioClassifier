from typing import Tuple, Dict
import torch


def frame_metrics(y_true: torch.Tensor, y_prob: torch.Tensor, threshold: float = 0.5) -> Dict[str, float]:
    y_pred = (y_prob >= threshold).float()
    tp = (y_true * y_pred).sum().item()
    fp = ((1 - y_true) * y_pred).sum().item()
    fn = (y_true * (1 - y_pred)).sum().item()
    precision = tp / (tp + fp + 1e-8)
    recall = tp / (tp + fn + 1e-8)
    f1 = 2 * precision * recall / (precision + recall + 1e-8)
    return {"precision": precision, "recall": recall, "f1": f1}


def compute_pos_weight(labels: torch.Tensor) -> torch.Tensor:
    # labels: (N, T, C) or (T, C)
    if labels.dim() == 3:
        C = labels.shape[-1]
        pos = labels.sum(dim=(0, 1))
        neg = labels.numel() / C - pos
    else:
        C = labels.shape[-1]
        pos = labels.sum(dim=0)
        neg = labels.shape[0] - pos
    pos_weight = torch.sqrt((neg + 1e-8) / (pos + 1e-8))
    return pos_weight