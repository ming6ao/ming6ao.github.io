"""The two training objectives.

Autoregressive loss:
    Predict each answer token from the prompt and the earlier answer tokens.
    The loss is the mean cross-entropy over answer positions.

Diffusion loss:
    Mask answer tokens independently with probability t per example.
    Keep the prompt visible. Predict the original token at each masked position.
    The loss is a weighted mean over sequences of the masked cross-entropy.
    The `inv_t` weight is the masking-rate weight of the continuous-time
    absorbing (masked) diffusion bound. See Sahoo et al., 2024, "Simple and
    Effective Masked Diffusion Language Models".
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from tasks import MASK


def ar_loss(
    model: nn.Module,
    prompt: torch.Tensor,
    answer: torch.Tensor,
) -> torch.Tensor:
    """Mean cross-entropy over the answer tokens only."""
    full = torch.cat([prompt, answer], dim=1)
    p = prompt.shape[1]
    logits = model(full[:, :-1])
    targets = full[:, 1:]
    # The first answer target sits at shift index p - 1.
    logits = logits[:, p - 1 :, :]
    targets = targets[:, p - 1 :]
    return F.cross_entropy(
        logits.reshape(-1, logits.shape[-1]), targets.reshape(-1)
    )


def diffusion_loss(
    model: nn.Module,
    prompt: torch.Tensor,
    answer: torch.Tensor,
    t_min: float = 1e-3,
    weighting: str = "inv_t",
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Masked diffusion loss over the answer region.

    Sample a mask rate t from a uniform distribution on [t_min, 1] for each
    example. Mask each answer token with probability t. The prompt stays clean.
    With `weighting="inv_t"`, each sequence contributes its masked
    cross-entropy divided by t. With `weighting="uniform"`, the weight is 1.
    """
    b, a_len = answer.shape
    p = prompt.shape[1]
    device = answer.device

    u = torch.rand(b, generator=generator, device=device)
    t = t_min + (1.0 - t_min) * u
    mask = torch.bernoulli(
        t[:, None].expand(b, a_len), generator=generator
    ).to(torch.bool)

    noised = torch.where(mask, torch.full_like(answer, MASK), answer)
    full = torch.cat([prompt, noised], dim=1)
    logits = model(full)[:, p:, :]

    ce = F.cross_entropy(
        logits.reshape(-1, logits.shape[-1]),
        answer.reshape(-1),
        reduction="none",
    ).view(b, a_len)
    n_masked = mask.sum(dim=1).clamp(min=1)
    per_seq = (ce * mask).sum(dim=1) / n_masked

    if weighting == "inv_t":
        return (per_seq / t).mean()
    if weighting == "uniform":
        return per_seq.mean()
    raise ValueError(f"unknown weighting: {weighting}")


def batch_loss(
    arch: str,
    model: nn.Module,
    prompt: torch.Tensor,
    answer: torch.Tensor,
    t_min: float = 1e-3,
    weighting: str = "inv_t",
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Dispatch to the loss for one architecture name."""
    if arch == "ar":
        return ar_loss(model, prompt, answer)
    if arch == "diffusion":
        return diffusion_loss(
            model, prompt, answer, t_min=t_min, weighting=weighting, generator=generator
        )
    raise ValueError(f"unknown arch: {arch}")
