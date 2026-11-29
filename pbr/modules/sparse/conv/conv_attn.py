"""attn conv 后端: 优化注意力卷积 (SPAttnConv3d / SPFusedAttnConv3d)。

与 conv_spconv.SparseConv3d 同接口, 模型结构无需感知后端。
C≤256 走整通道融合 flash 核; C>256 默认走 SPAttnConv3d 分块 checkpoint 路径 (更快);
SP_ATTN_HIGHC_FUSED=1 时高通道 vector/mean 改走通道分块融合核 (省 ~4GiB 显存, 慢 ~40%)。
算子超参经环境变量或 set_attn_conv() 配置。
"""
import os

import torch.nn as nn

from .. import SparseTensor
from .sp_attn_conv import SPAttnConv3d
from .sp_attn_conv_fused import SPFusedAttnConv3d
from .sp_attn_conv_fused_highc import SPFusedAttnConv3dHighC
from .sp_attn_conv_flex import SPFlexAttnConv3d, SPFlexAttnConv3dHighC

__all__ = ['SparseConv3d', 'set_attn_conv']

ATTN_CONV = {
    'query_mode': os.environ.get('SP_ATTN_QUERY_MODE', 'vector'),
    'compute_dtype': os.environ.get('SP_ATTN_COMPUTE_DTYPE', 'bf16'),
    'grad_w_mode': os.environ.get('SP_ATTN_GRAD_W_MODE', 'atomic'),
}


def set_attn_conv(**kwargs):
    ATTN_CONV.update(kwargs)


class SparseConv3d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, dilation=1,
                 padding=None, bias=True, indice_key=None):
        super().__init__()
        assert stride == 1 and padding is None, 'SCVAE 仅使用 stride=1 submanifold 卷积'
        kw = dict(ATTN_CONV)
        if kw['grad_w_mode'] == 'flex':
            # FlexGEMM 式: Cin/Cout ≤ 256 全融合 masked implicit GEMM; 更高通道走 explicit-GEMM 路径
            kw = {k: v for k, v in kw.items() if k in ('query_mode', 'compute_dtype')}
            cls = SPFlexAttnConv3d if (out_channels <= 256 and in_channels <= 256) else SPFlexAttnConv3dHighC
            self.conv = cls(in_channels, out_channels, kernel_size, 1, bias=bias, **kw)
        elif out_channels <= 256:
            self.conv = SPFusedAttnConv3d(in_channels, out_channels, kernel_size, 1, bias=bias, **kw)
        elif kw['query_mode'] in ('vector', 'mean') and os.environ.get('SP_ATTN_HIGHC_FUSED', '0') == '1':
            kw = {k: v for k, v in kw.items() if k in ('query_mode', 'compute_dtype')}
            self.conv = SPFusedAttnConv3dHighC(in_channels, out_channels, kernel_size, 1, bias=bias, **kw)
        else:
            kw = {k: v for k, v in kw.items() if k in ('query_mode', 'compute_dtype')}
            self.conv = SPAttnConv3d(in_channels, out_channels, kernel_size, 1, bias=bias, **kw)

    def forward(self, x: SparseTensor) -> SparseTensor:
        return self.conv(x)