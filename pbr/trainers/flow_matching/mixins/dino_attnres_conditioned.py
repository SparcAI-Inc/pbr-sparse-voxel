from __future__ import annotations

from typing import List, Union

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from .image_conditioned import ImageConditionedMixin


class DINOAttnResImageConditionedMixin(ImageConditionedMixin):
    """Image-conditioned mixin using attention-residual fusion over DINO blocks.

    This keeps the DINO encoder frozen. A separate trainable model named
    ``cond_fuser`` must be present in ``self.models`` / ``self.training_models``.
    """

    def __init__(self, *args, dino_condition_mode: str = "attn_res", **kwargs):
        super().__init__(*args, **kwargs)
        self.dino_condition_mode = str(dino_condition_mode)
        if self.dino_condition_mode not in {"attn_res", "final"}:
            raise ValueError(f"dino_condition_mode must be 'attn_res' or 'final', got {dino_condition_mode}.")

    def _prepare_image_tensor(self, image: Union[torch.Tensor, List[Image.Image]]) -> torch.Tensor:
        if isinstance(image, torch.Tensor):
            assert image.ndim == 4, "Image tensor should be batched (B, C, H, W)"
            return image
        if isinstance(image, list):
            assert all(isinstance(i, Image.Image) for i in image), "Image list should be list of PIL images"
            image = [i.resize((518, 518), Image.LANCZOS) for i in image]
            image = [np.array(i.convert('RGB')).astype(np.float32) / 255 for i in image]
            image = [torch.from_numpy(i).permute(2, 0, 1).float() for i in image]
            return torch.stack(image).cuda()
        raise ValueError(f"Unsupported type of image: {type(image)}")

    def _get_cond_fuser(self):
        if hasattr(self, 'training_models') and 'cond_fuser' in self.training_models:
            return self.training_models['cond_fuser']
        if hasattr(self, 'models') and 'cond_fuser' in self.models:
            return self.models['cond_fuser']
        raise KeyError("DINOAttnResImageConditionedMixin requires cfg.models.cond_fuser")

    def _with_optional_zero_fuser_dependency(self, cond: torch.Tensor) -> torch.Tensor:
        try:
            fuser = self._get_cond_fuser()
        except KeyError:
            return cond
        zero = None
        for param in fuser.parameters():
            term = param.sum() * 0.0
            zero = term if zero is None else zero + term
        if zero is None:
            return cond
        return cond + zero.to(device=cond.device, dtype=cond.dtype)

    def _extract_dino_block_features(self, image: torch.Tensor) -> torch.Tensor:
        if self.image_cond_model is None:
            self._init_image_cond_model()
        image = self.image_cond_model['transform'](image).cuda()
        model = self.image_cond_model['model']

        captured = []
        handles = []
        blocks = getattr(model, 'blocks', None)
        if blocks is not None:
            for block in blocks:
                def hook(_module, _inputs, output, store=captured):
                    if isinstance(output, tuple):
                        output = output[0]
                    store.append(output.detach())
                handles.append(block.register_forward_hook(hook))
        try:
            with torch.no_grad():
                out = model(image, is_training=True)
        finally:
            for handle in handles:
                handle.remove()

        if not captured:
            features = out['x_prenorm'].detach()
            captured = [features]
        stack = torch.stack([F.layer_norm(feat, feat.shape[-1:]) for feat in captured], dim=0)
        return stack

    def encode_image(self, image: Union[torch.Tensor, List[Image.Image]]) -> torch.Tensor:
        if self.dino_condition_mode == "final":
            cond = super().encode_image(image)
            return self._with_optional_zero_fuser_dependency(cond)
        image = self._prepare_image_tensor(image)
        block_features = self._extract_dino_block_features(image)
        fuser = self._get_cond_fuser()
        return fuser(block_features)