"""spconv 后端: SubMConv3d (kernel=3/stride=1, SCVAE 全部卷积均为 submanifold)。"""
import itertools

import torch.nn as nn

from .. import SparseTensor
from . import SPCONV_ALGO

__all__ = ['SparseConv3d']

_INDICE_COUNTER = itertools.count()


class SparseConv3d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, dilation=1,
                 padding=None, bias=True, indice_key=None):
        super().__init__()
        import spconv.pytorch as spconv
        assert stride == 1 and padding is None, 'SCVAE 仅使用 stride=1 submanifold 卷积'
        algo = None
        if SPCONV_ALGO == 'native':
            algo = spconv.ConvAlgo.Native
        elif SPCONV_ALGO == 'implicit_gemm':
            algo = spconv.ConvAlgo.MaskImplicitGemm
        if indice_key is None:
            indice_key = f'subm_{next(_INDICE_COUNTER)}'
        self.conv = spconv.SubMConv3d(in_channels, out_channels, kernel_size,
                                      dilation=dilation, bias=bias, indice_key=indice_key, algo=algo)

    def forward(self, x: SparseTensor) -> SparseTensor:
        import spconv.pytorch as spconv
        spatial_shape = (x.coords[:, 1:].amax(0) + 1).tolist()
        data = spconv.SparseConvTensor(x.feats, x.coords.int(), spatial_shape, x.shape[0])
        return x.replace(self.conv(data).features)