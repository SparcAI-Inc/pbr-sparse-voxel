import torch
import torch.nn as nn

__all__ = ['LayerNorm32']


class LayerNorm32(nn.LayerNorm):
    """始终在 fp32 下计算再转回原 dtype 的 LayerNorm (混合精度稳定性)。"""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return super().forward(x.float()).type(x.dtype)