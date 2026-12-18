"""Greedy decoders for both models.

Both functions return the answer tokens only.
The caller sets the model to eval mode.

Forward-pass counts:
    autoregressive  -> one pass per answer token
    diffusion       -> one pass per denoising step
"""

from __future__ import annotations

import torch
from torch import nn

from tasks import MASK


def _no_mask_logits(logits: torch.Tensor) -> torch.Tensor:
    """Block the mask token. A model must never output the mask token."""
    index = torch.tensor([MASK], device=logits.device)
    return logits.index_fill(-1, index, float("-inf"))


@torch.no_grad()
def ar_generate(
    model: nn.Module,
    prompt: torch.Tensor,
    n_tokens: int,
    greedy: bool = True,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Decode n_tokens answer tokens from left to right."""
    b, p = prompt.shape
    out = prompt
    generated = []
    for _ in range(n_tokens):
        logits = _no_mask_logits(model(out)[:, -1, :])
        if greedy:
            token = logits.argmax(dim=-1)
        else:
            probs = torch.softmax(logits, dim=-1)
            token = torch.multinomial(probs, 1, generator=generator).squeeze(-1)
        generated.append(token)
        out = torch.cat([out, token[:, None]], dim=1)
    return torch.stack(generated, dim=1)


@torch.no_grad()
def diffusion_generate(
    model: nn.Module,
    prompt: torch.Tensor,
    n_tokens: int,
    n_steps: int,
    greedy: bool = True,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Denoise a fully masked answer in n_steps passes.

    At each pass, the model predicts all masked tokens.
    The pass then reveals the most confident positions and keeps the rest masked.
    Each pass reveals an equal share of the remaining positions.
    The final pass reveals every remaining position.
    """
    if n_steps < 1:
        raise ValueError("n_steps must be at least 1")
    b, p = prompt.shape
    device = prompt.device
    x = torch.full((b, n_tokens), MASK, dtype=torch.long, device=device)
    vocab = model.cfg.vocab_size

    for step in range(n_steps):
        full = torch.cat([prompt, x], dim=1)
        logits = _no_mask_logits(model(full)[:, p:, :])
        probs = torch.softmax(logits, dim=-1)
        confidence, prediction = probs.max(dim=-1)
        if not greedy:
            prediction = torch.multinomial(
                probs.reshape(-1, vocab), 1, generator=generator
            ).view(b, n_tokens)

        masked = x == MASK
        remaining = masked.sum(dim=1)
        steps_left = n_steps - step
        if steps_left == 1:
            reveal = remaining
        else:
            reveal = torch.ceil(remaining.float() / steps_left).long()

        # Never unmask positions that are already decoded.
        confidence = confidence.masked_fill(~masked, -1.0)
        k = max(int(reveal.max().item()), 1)
        top = confidence.topk(k, dim=1).indices
        rank = torch.arange(k, device=device)[None, :]
        take = rank < reveal[:, None]
        selected = torch.zeros_like(masked).scatter(1, top, take)
        x = torch.where(selected, prediction, x)

    return x
