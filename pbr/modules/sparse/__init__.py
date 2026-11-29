"""稀疏模块 (对应 gpainter/modules/sparse)。

BACKEND 决定卷积实现: 'spconv' (原始稀疏卷积) 或 'attn' (优化注意力卷积)。
经环境变量 SPARSE_BACKEND 或 set_backend() 设置, 须在首次访问 SparseConv3d 前生效。
"""
from typing import Literal
import importlib
import os

BACKEND = 'spconv'

if os.environ.get('SPARSE_BACKEND') in ('spconv', 'attn'):
    BACKEND = os.environ['SPARSE_BACKEND']

print(f"[SPARSE] Backend: {BACKEND}")


def set_backend(backend: Literal['spconv', 'attn']):
    global BACKEND
    BACKEND = backend


__attributes = {
    'SparseTensor': 'basic',
    'SparseLinear': 'linear',
    'SparseConv3d': 'conv',
}

__all__ = list(__attributes.keys())


def __getattr__(name):
    if name not in globals():
        if name in __attributes:
            module = importlib.import_module(f".{__attributes[name]}", __name__)
            globals()[name] = getattr(module, name)
        else:
            raise AttributeError(f"module {__name__} has no attribute {name}")
    return globals()[name]