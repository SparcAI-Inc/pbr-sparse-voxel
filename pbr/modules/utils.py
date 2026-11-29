import torch.nn as nn

__all__ = ['zero_module', 'convert_module_to_f16', 'convert_module_to_f32']


def zero_module(module: nn.Module) -> nn.Module:
    for p in module.parameters():
        p.data.zero_()
    return module


FP16_MODULES = (nn.Conv1d, nn.Conv2d, nn.Conv3d, nn.Linear)


def convert_module_to_f16(l):
    if isinstance(l, FP16_MODULES):
        for p in l.parameters():
            p.data = p.data.half()


def convert_module_to_f32(l):
    if isinstance(l, FP16_MODULES):
        for p in l.parameters():
            p.data = p.data.float()