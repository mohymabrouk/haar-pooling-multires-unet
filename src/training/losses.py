import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, List



def mse_loss(pred: torch.Tensor, target: torch.Tensor,
             reduction: str = 'mean') -> torch.Tensor:
    return F.mse_loss(pred, target, reduction=reduction)

def dice_loss(pred: torch.Tensor, target: torch.Tensor,
              smooth: float = 1e-6) -> torch.Tensor:
    pred_flat = pred.contiguous().view(-1)
    target_flat = target.contiguous().view(-1)
    intersection = (pred_flat * target_flat).sum()
    union = pred_flat.sum() + target_flat.sum()
    dice = (2. * intersection + smooth) / (union + smooth)
    return 1. - dice

def bce_dice_loss(pred: torch.Tensor, target: torch.Tensor,
                  bce_weight: float = 0.5, dice_weight: float = 0.5,
                  smooth: float = 1e-6) -> torch.Tensor:
    bce = F.binary_cross_entropy_with_logits(pred, target)
    pred_sigmoid = torch.sigmoid(pred)
    dice = dice_loss(pred_sigmoid, target, smooth)
    return bce_weight * bce + dice_weight * dice

def cross_entropy_loss(pred: torch.Tensor, target: torch.Tensor,
                       weight: Optional[torch.Tensor] = None,
                       reduction: str = 'mean') -> torch.Tensor:
    return F.cross_entropy(pred, target, weight=weight, reduction=reduction)

def focal_loss(pred: torch.Tensor, target: torch.Tensor,
               alpha: float = 0.25, gamma: float = 2.0,
               reduction: str = 'mean') -> torch.Tensor:
    probs = F.softmax(pred, dim=1)
    target_one_hot = F.one_hot(target, num_classes=pred.size(1)).float()
    probs_true = torch.sum(probs * target_one_hot, dim=1)
    modulating_factor = (1 - probs_true) ** gamma
    ce_loss = F.cross_entropy(pred, target, reduction='none')
    focal_loss = alpha * modulating_factor * ce_loss
    if reduction == 'mean':
        return focal_loss.mean()
    elif reduction == 'sum':
        return focal_loss.sum()
    else:
        return focal_loss
    
def huber_loss(pred: torch.Tensor, target: torch.Tensor,
               delta: float = 1.0, reduction: str = 'mean') -> torch.Tensor:
    return F.huber_loss(pred, target, delta=delta, reduction=reduction)
def perceptual_loss(pred: torch.Tensor, target: torch.Tensor,
                    feature_extractor: nn.Module,
                    layers: List[str] = ['relu1_2', 'relu2_2', 'relu3_3', 'relu4_3'],
                    weights: Optional[List[float]] = None) -> torch.Tensor:
    if weights is None:
        weights = [1.0] * len(layers)
    pred_features = feature_extractor(pred, layers)
    target_features = feature_extractor(target, layers)
    loss = 0.0
    for i, layer in enumerate(layers):
        loss += weights[i] * F.mse_loss(pred_features[layer], target_features[layer])
    return loss

class CompositeLoss(nn.Module):
    def __init__(self, losses: List[nn.Module], weights: Optional[List[float]] = None):
        super().__init__()
        self.losses = nn.ModuleList(losses)
        self.weights = weights or [1.0] * len(losses)
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        total_loss = 0.0
        for loss_fn, weight in zip(self.losses, self.weights):
            total_loss += weight * loss_fn(pred, target)
        return total_loss