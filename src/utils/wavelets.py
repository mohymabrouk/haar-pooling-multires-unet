import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, List, Dict, Optional
import numpy as np



def haar_1d_forward(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    assert x.shape[-1] % 2 == 0, "Input length must be even"
    x_even = x[..., ::2]  
    x_odd = x[..., 1::2]  
    low = (x_even + x_odd) / torch.sqrt(torch.tensor(2.0, device=x.device))
    high = (x_even - x_odd) / torch.sqrt(torch.tensor(2.0, device=x.device))
    return low, high

def haar_1d_inverse(low: torch.Tensor, high: torch.Tensor) -> torch.Tensor:
    x_even = (low + high) / torch.sqrt(torch.tensor(2.0, device=low.device))
    x_odd = (low - high) / torch.sqrt(torch.tensor(2.0, device=low.device))
    shape = list(low.shape)
    shape[-1] *= 2
    x = torch.zeros(shape, device=low.device)
    x[..., ::2] = x_even
    x[..., 1::2] = x_odd
    return x

def haar_2d_forward(img: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, 
                                                 torch.Tensor, torch.Tensor]:
    B, C, H, W = img.shape
    assert H % 2 == 0 and W % 2 == 0, "Image dimensions must be even"
    img_reshaped = img.view(B * C, 1, H, W)
    rows_low, rows_high = haar_1d_forward(img_reshaped.squeeze(1))
    rows_low = rows_low.view(B * C, 1, H // 2, W)
    rows_high = rows_high.view(B * C, 1, H // 2, W)
    LL, LH = haar_1d_forward(rows_low.squeeze(1))
    HL, HH = haar_1d_forward(rows_high.squeeze(1))
    LL = LL.view(B, C, H // 2, W // 2)
    LH = LH.view(B, C, H // 2, W // 2)
    HL = HL.view(B, C, H // 2, W // 2)
    HH = HH.view(B, C, H // 2, W // 2)
    return LL, LH, HL, HH
def haar_2d_inverse(LL: torch.Tensor, LH: torch.Tensor, 
                    HL: torch.Tensor, HH: torch.Tensor) -> torch.Tensor:
    B, C, H, W = LL.shape
    LL_flat = LL.view(B * C, H, W)
    LH_flat = LH.view(B * C, H, W)
    HL_flat = HL.view(B * C, H, W)
    HH_flat = HH.view(B * C, H, W)
    rows_low = haar_1d_inverse(LL_flat, LH_flat)
    rows_high = haar_1d_inverse(HL_flat, HH_flat)
    img_flat = haar_1d_inverse(
        rows_low.view(B * C, H * 2, W),
        rows_high.view(B * C, H * 2, W)
    )
    img = img_flat.view(B, C, H * 2, W * 2)
    return img


def dwt_multilevel_2d(img: torch.Tensor, levels: int = 3) -> List[Tuple]:
    coeffs = []
    current = img
    for i in range(levels):
        if current.shape[-2] < 2 or current.shape[-1] < 2:
            break
        LL, LH, HL, HH = haar_2d_forward(current)
        coeffs.append((LL, LH, HL, HH))
        current = LL
    return coeffs

def avgpool_as_projection(img: torch.Tensor, levels: int) -> List[torch.Tensor]:
    projections = [img]
    current = img
    for i in range(levels):
        current = F.avg_pool2d(current, kernel_size=2, stride=2)
        projections.append(current)
    return projections
def energy_per_band(coeffs: List[Tuple]) -> Dict[str, float]:
    energy_dict = {}
    for i, (LL, LH, HL, HH) in enumerate(coeffs):
        energy_dict[f'LL{i+1}'] = torch.sum(LL ** 2).item()
        energy_dict[f'LH{i+1}'] = torch.sum(LH ** 2).item()
        energy_dict[f'HL{i+1}'] = torch.sum(HL ** 2).item()
        energy_dict[f'HH{i+1}'] = torch.sum(HH ** 2).item()
    total_energy = sum(energy_dict.values())
    norm_dict = {k: v / total_energy for k, v in energy_dict.items()}
    return {
        'absolute': energy_dict,
        'normalized': norm_dict,
        'total': total_energy
    }
def analyze_frequency_decay(coeffs: List[Tuple], level: int = 0) -> Dict[str, torch.Tensor]:
    if level >= len(coeffs):
        return {}
    LL, LH, HL, HH = coeffs[level]
    stats = {
        'LH_mean': torch.mean(torch.abs(LH)),
        'LH_std': torch.std(LH),
        'HL_mean': torch.mean(torch.abs(HL)),
        'HL_std': torch.std(HL),
        'HH_mean': torch.mean(torch.abs(HH)),
        'HH_std': torch.std(HH),
        'LL_energy_ratio': torch.sum(LL ** 2) / (torch.sum(LH ** 2) + torch.sum(HL ** 2) + torch.sum(HH ** 2) + 1e-8)
    }
    return stats
def get_wavelet_filters(device: torch.device = 'cpu') -> Dict[str, torch.Tensor]:
    sqrt2 = torch.sqrt(torch.tensor(2.0))
    filters = {
        'low': torch.tensor([1.0, 1.0], device=device) / sqrt2,
        'high': torch.tensor([1.0, -1.0], device=device) / sqrt2
    }
    return filters
class HaarWavelet(nn.Module):
    def __init__(self):
        super().__init__()
    def forward(self, x: torch.Tensor) -> Tuple:
        return haar_2d_forward(x)
    def inverse(self, LL: torch.Tensor, LH: torch.Tensor,
                HL: torch.Tensor, HH: torch.Tensor) -> torch.Tensor:
        return haar_2d_inverse(LL, LH, HL, HH)