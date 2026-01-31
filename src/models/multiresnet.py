import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional, Tuple, Union
import math
from .unet import ResBlock, Upsample
from ..utils.wavelets import haar_2d_forward, haar_2d_inverse, dwt_multilevel_2d
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional

class MultiResolutionProjector(nn.Module):

    def __init__(
        self,
        method: str = "haar",
        levels: int = 4,
        learnable: bool = False,
        in_channels: Optional[int] = None,
    ):
        super().__init__()
        self.method = method
        self.levels = levels
        self.learnable = learnable
        self.in_channels = in_channels  
        if self.learnable:
            if self.in_channels is None:
                raise ValueError(
                    "MultiResolutionProjector(learnable=True) requires in_channels."
                )
            self.convs = nn.ModuleList()
            for _ in range(levels):
                conv = nn.Conv2d(
                    in_channels=self.in_channels,
                    out_channels=4 * self.in_channels,
                    kernel_size=2,
                    stride=2,
                    bias=False,
                    groups=self.in_channels,
                )
                if method == "haar":
                    base = torch.tensor(
                        [
                            [[[1,  1],
                              [1,  1]]],   
                            [[[1,  1],
                              [-1, -1]]],  
                            [[[1, -1],
                              [1, -1]]],   
                            [[[1, -1],
                              [-1,  1]]],  
                        ],
                        dtype=torch.float32,
                    ) / 2.0
                    conv.weight.data = base.repeat(self.in_channels, 1, 1, 1)
                self.convs.append(conv)
    def project(self, x: torch.Tensor, stage_idx: int) -> torch.Tensor:
        if self.method == "haar":
            if self.learnable:
                if not hasattr(self, "convs") or self.convs is None:
                    raise RuntimeError("Learnable projector: self.convs not initialized.")
                if stage_idx < 0 or stage_idx >= len(self.convs):
                    raise IndexError(
                        f"stage_idx={stage_idx} out of range for {len(self.convs)} conv stages"
                    )
                proj = self.convs[stage_idx](x)  
                ll = proj[:, 0::4, :, :]         
                return ll
            else:
                B, C, H, W = x.shape
                projections = []
                for c in range(C):
                    x_c = x[:, c:c+1, :, :]
                    ll, _, _, _ = haar_2d_forward(x_c)
                    projections.append(ll)
                return torch.cat(projections, dim=1)
        elif self.method == "avgpool":
            return F.avg_pool2d(x, kernel_size=2, stride=2)
        else:
            raise ValueError(f"Unknown projection method: {self.method}")
    def all_levels(self, x: torch.Tensor, J: Optional[int] = None) -> List[torch.Tensor]:
        J = self.levels if J is None else J
        if J < 0:
            raise ValueError(f"J must be >= 0, got {J}")
        levels = [x]
        h = x
        for stage_idx in range(J):
            h = self.project(h, stage_idx=stage_idx)
            levels.append(h)
        return levels
class MultiResNet(nn.Module):
    def __init__(self, in_channels: int, out_channels: int,
                 base_channels: int = 64, depth: int = 4,
                 projector: Optional[MultiResolutionProjector] = None,
                 num_res_blocks: int = 2,
                 time_emb_dim: Optional[int] = None,
                 norm: str = 'group', act: str = 'silu',
                 dropout: float = 0.0,
                 upsample_method: str = 'nearest',
                 precondition: bool = True):
        super().__init__()
        self.projector = projector or MultiResolutionProjector(method='haar', levels=depth)
        self.time_emb_dim = time_emb_dim
        if time_emb_dim is not None:
            self.time_emb_mlp = nn.Sequential(
                nn.Linear(time_emb_dim, time_emb_dim * 4),
                nn.SiLU(),
                nn.Linear(time_emb_dim * 4, time_emb_dim)
            )
        self.init_convs = nn.ModuleList()
        for i in range(depth + 1):  
            channels = base_channels * (2 ** min(i, 3))  
            conv = nn.Conv2d(in_channels, channels, kernel_size=3, padding=1)
            self.init_convs.append(conv)
        self.blocks = nn.ModuleList()
        for i in range(depth + 1):
            level_blocks = nn.ModuleList()
            channels = base_channels * (2 ** min(i, 3))
            for _ in range(num_res_blocks):
                block = ResBlock(channels, channels, time_emb_dim,
                               norm, act, dropout)
                level_blocks.append(block)
            self.blocks.append(level_blocks)
        self.upsample_blocks = nn.ModuleList()
        self.precondition = precondition
        if precondition:
            self.precond_weights = nn.ParameterList()
            for i in range(depth):
                lvl_coarse = depth - i      
                lvl_fine   = depth - i - 1  
                channels_in  = base_channels * (2 ** min(lvl_coarse, 3))
                channels_out = base_channels * (2 ** min(lvl_fine, 3))
                weight = nn.Parameter(torch.randn(channels_out, channels_in, 1, 1))
                nn.init.kaiming_normal_(weight)
                self.precond_weights.append(weight)
        for i in range(depth):
            lvl_coarse = depth - i      
            lvl_fine   = depth - i - 1  
            channels_in  = base_channels * (2 ** min(lvl_coarse, 3))  
            channels_out = base_channels * (2 ** min(lvl_fine, 3))    
            upsample = Upsample(upsample_method, channels_in)
            self.upsample_blocks.append(upsample)
            fusion_conv = nn.Conv2d(2 * channels_out, channels_out,
                        kernel_size=3, padding=1)
            self.upsample_blocks.append(fusion_conv)
        final_channels = base_channels  
        self.final_norm = nn.GroupNorm(min(32, final_channels), final_channels)
        self.final_act = nn.SiLU(inplace=True)
        self.final_conv = nn.Conv2d(final_channels, out_channels, kernel_size=3, padding=1)
    def forward(self, x: torch.Tensor,
                t_emb: Optional[torch.Tensor] = None) -> torch.Tensor:
        if t_emb is not None and self.time_emb_dim is not None:
            t_emb = self.time_emb_mlp(t_emb)
        levels = self.projector.all_levels(x, self.projector.levels)
        level_features = []
        for i, level_input in enumerate(levels):
            h = self.init_convs[i](level_input)
            for block in self.blocks[i]:
                h = block(h, t_emb)
            level_features.append(h)
        h = level_features[-1]  
        for i in range(self.projector.levels):
            fine_features = level_features[-(i + 2)]
            if self.precondition:
                h = F.conv2d(h, self.precond_weights[i], padding=0)
            h = self.upsample_blocks[2*i](h)  
            h = torch.cat([h, fine_features], dim=1)
            h = self.upsample_blocks[2*i + 1](h)  
        h = self.final_norm(h)
        h = self.final_act(h)
        h = self.final_conv(h)
        return h
class MultiResNetV2(nn.Module):
    def __init__(self, in_channels: int, out_channels: int,
                 base_channels: int = 64, depth: int = 4,
                 projector: Optional[MultiResolutionProjector] = None,
                 **kwargs):
        super().__init__()
        self.projector = projector or MultiResolutionProjector(method='haar', levels=depth)
        from .unet import ResidualUNet
        self.unet = ResidualUNet(
            in_channels=in_channels,
            out_channels=out_channels,
            base_channels=base_channels,
            depth=depth,
            **kwargs
        )
        self.skip_cache = {}
    def forward(self, x: torch.Tensor, t_emb: Optional[torch.Tensor] = None) -> torch.Tensor:
        levels = self.projector.all_levels(x, self.unet.depth)
        self.skip_cache["projections"] = levels
        input_to_unet = levels[-1]
        output = self.unet(input_to_unet, t_emb)
        if output.shape[-2:] != x.shape[-2:]:
            output = F.interpolate(output, size=x.shape[-2:], mode="bilinear", align_corners=False)
        return output