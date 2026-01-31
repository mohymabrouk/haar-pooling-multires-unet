import torch
import torch.nn.functional as F
import numpy as np
from typing import Optional, List, Dict

def accuracy(pred: torch.Tensor, target: torch.Tensor,
             topk: int = 1) -> torch.Tensor:
    with torch.no_grad():
        if pred.ndim == 1:
            pred_labels = (pred > 0.5).long()
            correct = (pred_labels == target).float().mean()
        else:
            _, pred_topk = pred.topk(topk, dim=1)
            correct = pred_topk.eq(target.view(-1, 1)).sum().float()
            correct = correct / target.size(0)
        return correct
    
def dice_coeff(pred: torch.Tensor, target: torch.Tensor,
               smooth: float = 1e-6) -> torch.Tensor:
    pred_flat = pred.contiguous().view(-1)
    target_flat = target.contiguous().view(-1)
    intersection = (pred_flat * target_flat).sum()
    union = pred_flat.sum() + target_flat.sum()
    dice = (2. * intersection + smooth) / (union + smooth)
    return dice

def iou(pred: torch.Tensor, target: torch.Tensor,
        smooth: float = 1e-6) -> torch.Tensor:
    pred_binary = (pred > 0.5).float()
    pred_flat = pred_binary.contiguous().view(-1)
    target_flat = target.contiguous().view(-1)
    intersection = (pred_flat * target_flat).sum()
    union = pred_flat.sum() + target_flat.sum() - intersection
    iou = (intersection + smooth) / (union + smooth)
    return iou

def psnr(pred: torch.Tensor, target: torch.Tensor,
         max_val: float = 1.0) -> torch.Tensor:
    mse = F.mse_loss(pred, target, reduction='mean')
    psnr = 20 * torch.log10(max_val / torch.sqrt(mse + 1e-8))
    return psnr

def ssim(pred: torch.Tensor, target: torch.Tensor,
         window_size: int = 11, sigma: float = 1.5,
         max_val: float = 1.0) -> torch.Tensor:
    assert pred.shape == target.shape, "Input shapes must match"
    def create_window(window_size, sigma, channel):
        coords = torch.arange(window_size, dtype=torch.float32, device=pred.device)
        coords -= window_size // 2
        g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
        g = g / g.sum()
        window = g.ger(g).unsqueeze(0).unsqueeze(0)
        window = window.expand(channel, 1, window_size, window_size)
        return window
    C = pred.size(1)
    window = create_window(window_size, sigma, C)
    mu_pred = F.conv2d(pred, window, padding=window_size//2, groups=C)
    mu_target = F.conv2d(target, window, padding=window_size//2, groups=C)
    mu_pred_sq = mu_pred.pow(2)
    mu_target_sq = mu_target.pow(2)
    mu_pred_target = mu_pred * mu_target
    sigma_pred_sq = F.conv2d(pred * pred, window, padding=window_size//2, groups=C) - mu_pred_sq
    sigma_target_sq = F.conv2d(target * target, window, padding=window_size//2, groups=C) - mu_target_sq
    sigma_pred_target = F.conv2d(pred * target, window, padding=window_size//2, groups=C) - mu_pred_target
    C1 = (0.01 * max_val) ** 2
    C2 = (0.03 * max_val) ** 2
    ssim_map = ((2 * mu_pred_target + C1) * (2 * sigma_pred_target + C2)) / \
               ((mu_pred_sq + mu_target_sq + C1) * (sigma_pred_sq + sigma_target_sq + C2))
    return ssim_map.mean()

def compute_classification_metrics(pred: torch.Tensor, target: torch.Tensor,
                                   num_classes: Optional[int] = None) -> Dict[str, float]:
    with torch.no_grad():
        if pred.ndim == 1:
            pred_labels = (pred > 0.5).long()
            num_classes = 2
        else:
            pred_labels = pred.argmax(dim=1)
            if num_classes is None:
                num_classes = pred.size(1)
        cm = torch.zeros(num_classes, num_classes, dtype=torch.int64, device=pred.device)
        for t, p in zip(target.view(-1), pred_labels.view(-1)):
            cm[t.long(), p.long()] += 1
        metrics = {}
        for i in range(num_classes):
            tp = cm[i, i]
            fp = cm[:, i].sum() - tp
            fn = cm[i, :].sum() - tp
            tn = cm.sum() - tp - fp - fn
            precision = tp.float() / (tp + fp + 1e-8)
            recall = tp.float() / (tp + fn + 1e-8)
            f1 = 2 * precision * recall / (precision + recall + 1e-8)
            accuracy = (tp + tn).float() / cm.sum()
            metrics[f'class_{i}_precision'] = precision.item()
            metrics[f'class_{i}_recall'] = recall.item()
            metrics[f'class_{i}_f1'] = f1.item()
            metrics[f'class_{i}_accuracy'] = accuracy.item()
        metrics['macro_precision'] = np.mean([metrics[f'class_{i}_precision'] for i in range(num_classes)])
        metrics['macro_recall'] = np.mean([metrics[f'class_{i}_recall'] for i in range(num_classes)])
        metrics['macro_f1'] = np.mean([metrics[f'class_{i}_f1'] for i in range(num_classes)])
        metrics['accuracy'] = torch.diag(cm).sum().float() / cm.sum()
        return metrics
    
def compute_segmentation_metrics(pred: torch.Tensor, target: torch.Tensor,
                                 num_classes: Optional[int] = None) -> Dict[str, float]:
    with torch.no_grad():
        if target.ndim == 3:
            if num_classes is None:
                num_classes = pred.size(1)
            target_one_hot = F.one_hot(target, num_classes).permute(0, 3, 1, 2).float()
        else:
            target_one_hot = target
            if num_classes is None:
                num_classes = target.size(1)
        if pred.size(1) != num_classes:
            pred = F.softmax(pred, dim=1)
        metrics = {}
        dice_scores = []
        iou_scores = []
        for i in range(num_classes):
            pred_class = pred[:, i:i+1]
            target_class = target_one_hot[:, i:i+1]
            dice = dice_coeff(pred_class, target_class)
            dice_scores.append(dice.item())
            iou_val = iou(pred_class, target_class)
            iou_scores.append(iou_val.item())
            metrics[f'class_{i}_dice'] = dice.item()
            metrics[f'class_{i}_iou'] = iou_val.item()
        metrics['mean_dice'] = np.mean(dice_scores)
        metrics['mean_iou'] = np.mean(iou_scores)
        return metrics