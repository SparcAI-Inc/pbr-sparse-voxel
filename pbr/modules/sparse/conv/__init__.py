"""稀疏卷积入口: 按 BACKEND 分派 conv_spconv / conv_attn (对应 gpainter/modules/sparse/conv)。"""
import os

from .. import BACKEND

SPCONV_ALGO = 'auto'    # 'auto', 'implicit_gemm', 'native'

if os.environ.get('SPCONV_ALGO') in ('auto', 'implicit_gemm', 'native'):
    SPCONV_ALGO = os.environ['SPCONV_ALGO']

if BACKEND == 'spconv':
    from .conv_spconv import *
elif BACKEND == 'attn':
    from .conv_attn import *
else:
    raise ValueError(f"Unknown sparse backend: {BACKEND}")