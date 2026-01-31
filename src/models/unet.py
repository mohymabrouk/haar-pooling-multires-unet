import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, List, Tuple, Union

class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3,
                 stride: int = 1, padding: Union[str, int] = 1,
                 norm: Optional[str] = 'group', act: Optional[str] = 'silu',
                 dropout: float = 0.0):
        super().__init__()
        layers = []
        conv = nn.Conv2d(in_ch, out_ch, kernel_size=kernel_size,
                        stride=stride, padding=padding, bias=norm is None)
        layers.append(conv)
        if norm == 'group':
            layers.append(nn.GroupNorm(min(32, out_ch), out_ch))
        elif norm == 'batch':
            layers.append(nn.BatchNorm2d(out_ch))
        elif norm == 'instance':
            layers.append(nn.InstanceNorm2d(out_ch))
        elif norm is not None:
            raise ValueError(f"Unknown normalization: {norm}")
        if act == 'silu':
            layers.append(nn.SiLU(inplace=True))
        elif act == 'relu':
            layers.append(nn.ReLU(inplace=True))
        elif act == 'gelu':
            layers.append(nn.GELU())
        elif act is not None:
            raise ValueError(f"Unknown activation: {act}")
        if dropout > 0:
            layers.append(nn.Dropout2d(dropout))
        self.block = nn.Sequential(*layers)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)
    
class ResBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: Optional[int] = None,
                 time_emb_dim: Optional[int] = None,
                 norm: str = 'group', act: str = 'silu',
                 dropout: float = 0.0):
        super().__init__()
        out_ch = out_ch or in_ch
        self.conv1 = ConvBlock(in_ch, out_ch, norm=norm, act=act)
        self.conv2 = ConvBlock(out_ch, out_ch, norm=norm, act=act, dropout=dropout)
        self.shortcut = (nn.Conv2d(in_ch, out_ch, 1) 
                        if in_ch != out_ch else nn.Identity())
        self.time_emb_proj = None
        if time_emb_dim is not None:
            self.time_emb_proj = nn.Sequential(
                nn.SiLU(),
                nn.Linear(time_emb_dim, out_ch * 2)
            )
    def forward(self, x: torch.Tensor, 
                t_emb: Optional[torch.Tensor] = None) -> torch.Tensor:
        h = self.conv1(x)
        if t_emb is not None and self.time_emb_proj is not None:
            t_emb = self.time_emb_proj(t_emb)[:, :, None, None]
            scale, shift = torch.chunk(t_emb, 2, dim=1)
            h = h * (1 + scale) + shift
        h = self.conv2(h)
        return h + self.shortcut(x)
    
class Downsample(nn.Module):
    def __init__(self, method: str = 'avgpool', channels: Optional[int] = None,
                 factor: int = 2):
        super().__init__()
        self.method = method
        self.factor = factor
        if method == 'avgpool':
            self.downsample = nn.AvgPool2d(factor, stride=factor)
        elif method == 'maxpool':
            self.downsample = nn.MaxPool2d(factor, stride=factor)
        elif method == 'conv_stride':
            assert channels is not None, "channels required for conv_stride"
            self.downsample = nn.Conv2d(channels, channels, 
                                       kernel_size=3, stride=factor, padding=1)
        elif method == 'conv':
            assert channels is not None, "channels required for conv"
            self.downsample = nn.Sequential(
                nn.Conv2d(channels, channels, kernel_size=3, padding=1),
                nn.AvgPool2d(factor, stride=factor)
            )
        else:
            raise ValueError(f"Unknown downsample method: {method}")
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.downsample(x)
    
class Upsample(nn.Module):
    def __init__(self, method: str = 'nearest', channels: Optional[int] = None,
                 factor: int = 2):
        super().__init__()
        self.method = method
        self.factor = factor
        if method == 'nearest':
            self.upsample = lambda x: F.interpolate(x, scale_factor=factor, 
                                                   mode='nearest')
        elif method == 'bilinear':
            self.upsample = lambda x: F.interpolate(x, scale_factor=factor, 
                                                   mode='bilinear', 
                                                   align_corners=False)
        elif method == 'conv_transpose':
            assert channels is not None, "channels required for conv_transpose"
            self.upsample = nn.ConvTranspose2d(channels, channels, 
                                             kernel_size=factor, stride=factor)
        else:
            raise ValueError(f"Unknown upsample method: {method}")
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.upsample(x)
class ResidualUNet(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, 
                 base_channels: int = 64, depth: int = 4,
                 channel_mult: Optional[List[int]] = None,
                 num_res_blocks: int = 2,
                 time_emb_dim: Optional[int] = None,
                 norm: str = 'group', act: str = 'silu',
                 dropout: float = 0.0,
                 downsample_method: str = 'avgpool',
                 upsample_method: str = 'nearest',
                 attention_levels: Optional[List[int]] = None):
        super().__init__()
        if channel_mult is None:
            channel_mult = [2**i for i in range(depth)]
        self.time_emb_dim = time_emb_dim
        if time_emb_dim is not None:
            self.time_emb_mlp = nn.Sequential(
                nn.Linear(time_emb_dim, time_emb_dim * 4),
                nn.SiLU(),
                nn.Linear(time_emb_dim * 4, time_emb_dim)
            )
        self.init_conv = nn.Conv2d(in_channels, base_channels, 
                                  kernel_size=3, padding=1)
        self.encoder = nn.ModuleList()
        self.downsample_blocks = nn.ModuleList()
        input_ch = base_channels
        for i in range(depth):
            output_ch = base_channels * channel_mult[i]
            level_blocks = nn.ModuleList()
            for _ in range(num_res_blocks):
                block = ResBlock(input_ch, output_ch, time_emb_dim, 
                               norm, act, dropout)
                level_blocks.append(block)
                input_ch = output_ch
            self.encoder.append(level_blocks)
            if i < depth - 1:
                downsample = Downsample(downsample_method, input_ch)
                self.downsample_blocks.append(downsample)
        self.middle_block = ResBlock(input_ch, input_ch, time_emb_dim,
                                   norm, act, dropout)
        self.decoder = nn.ModuleList()
        self.upsample_blocks = nn.ModuleList()
        for i in reversed(range(depth)):
            output_ch = base_channels * channel_mult[i]
            if i < depth - 1:
                upsample_ch = input_ch + output_ch  
            else:
                upsample_ch = input_ch
            if i < depth - 1:
                upsample = Upsample(upsample_method, upsample_ch)
                self.upsample_blocks.append(upsample)
            level_blocks = nn.ModuleList()
            for _ in range(num_res_blocks):
                block = ResBlock(upsample_ch, output_ch, time_emb_dim,
                               norm, act, dropout)
                level_blocks.append(block)
                upsample_ch = output_ch
            self.decoder.append(level_blocks)
            input_ch = output_ch
        self.final_conv = nn.Sequential(
            nn.GroupNorm(min(32, input_ch), input_ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(input_ch, out_channels, kernel_size=3, padding=1)
        )
        self.attention_levels = attention_levels or []
        self.attention_blocks = nn.ModuleDict()
        for level in self.attention_levels:
            if level < depth:
                ch = base_channels * channel_mult[level]
                self.attention_blocks[str(level)] = nn.MultiheadAttention(
                    ch, num_heads=8, batch_first=True
                )
    def forward(self, x: torch.Tensor, 
                t_emb: Optional[torch.Tensor] = None) -> torch.Tensor:
        if t_emb is not None and self.time_emb_dim is not None:
            t_emb = self.time_emb_mlp(t_emb)
        h = self.init_conv(x)
        skips = []
        for i, level_blocks in enumerate(self.encoder):
            for block in level_blocks:
                h = block(h, t_emb)
            if i in self.attention_levels:
                B, C, H, W = h.shape
                h_flat = h.view(B, C, H*W).transpose(1, 2)  
                attn_out, _ = self.attention_blocks[str(i)](h_flat, h_flat, h_flat)
                h = attn_out.transpose(1, 2).view(B, C, H, W)
            skips.append(h)
            if i < len(self.downsample_blocks):
                h = self.downsample_blocks[i](h)
        h = self.middle_block(h, t_emb)
        for i, level_blocks in enumerate(self.decoder):
            skip = skips[-(i+1)]
            if i > 0:
                h = self.upsample_blocks[i-1](h)
            if h.shape[-2:] != skip.shape[-2:]:
                h = F.interpolate(h, size=skip.shape[-2:], mode="nearest")
            if i > 0:
                h = torch.cat([h, skip], dim=1)
            for block in level_blocks:
                h = block(h, t_emb)
        return self.final_conv(h)