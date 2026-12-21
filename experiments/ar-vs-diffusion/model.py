"""Default autoregressive and diffusion arms of the shared transformer.

The backbone lives in ``transformer.py``. Each arm only chooses attention
causality and how the loss is computed.
"""

from __future__ import annotations

import torch
from torch.nn import functional as F

from transformer import (
    ModelConfig,
    Transformer,
    block_mask_token,
    build_model_from_classes,
    count_parameters,
)


class GPT(Transformer):
    """Causal next-character model."""

    causal = True

    def compute_loss(self, logits, targets, mask=None):
        logits = block_mask_token(logits, self.mask_token_id)
        loss = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]), targets.reshape(-1)
        )
        return logits, loss


def sample_diffusion_mask(batch_size, block_size, generator, device):
    """Sample a boolean (batch, block) mask for diffusion training."""
    mask_probs = torch.rand(batch_size, 1, generator=generator, device=device)
    return torch.rand(batch_size, block_size, generator=generator, device=device) < mask_probs


class Diffusion(Transformer):
    """Bidirectional masked-token model."""

    def compute_loss(self, logits, targets, mask=None):
        if mask is None:
            raise ValueError("diffusion loss requires a mask")
        per_token = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]),
            targets.reshape(-1),
            reduction="none",
        )
        mask = mask.reshape(-1)
        loss = (per_token * mask).sum() / mask.sum().clamp(min=1)
        return logits, loss


def build_model(cfg: ModelConfig, arch: str, seed: int | None = None) -> Transformer:
    classes = {"ar": GPT, "diffusion": Diffusion}
    return build_model_from_classes(cfg, arch, classes, seed)


def shared_state_equal(
    cfg: ModelConfig, seed: int = 0, atol: float = 0.0
) -> bool:
    """Test helper: AR and diffusion have identical initialized weights."""
    ar = build_model(cfg, "ar", seed=seed)
    diff = build_model(cfg, "diffusion", seed=seed)
    for (name, a), (_, b) in zip(ar.state_dict().items(), diff.state_dict().items()):
        if name.startswith("cos") or name.startswith("sin"):
            continue
        if not torch.equal(a, b):
            return False
    return count_parameters(ar) == count_parameters(diff)
