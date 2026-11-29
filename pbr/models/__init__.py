import importlib

__attributes = {
    "SparsePBRSCVAEModel": "pbr_sparse_scvae",
    "SparsePBRSCVAEAttnDownModel": "pbr_sparse_scvae_k2attn_down",
    "SparsePBRUNetDiTModel": "pbr_sparse_unet_dit",
    "SparsePBRUNetTapConvDiTModel": "pbr_sparse_unet_dit",
    "SparsePBRUNetAttnConvDiTModel": "pbr_sparse_unet_attnconv_dit",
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