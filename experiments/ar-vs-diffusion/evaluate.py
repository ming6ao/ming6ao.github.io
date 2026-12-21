"""Common accuracy and diffusion-native diagnostics."""

from __future__ import annotations

import torch

from data import CharData, full_block_windows, next_char_windows
from model import block_mask_token


@torch.no_grad()
def common_next_accuracy(
    model: torch.nn.Module,
    data: CharData,
    arch: str,
    split: str,
    device: torch.device,
    batch_size: int = 64,
    stride: int = 32,
    max_windows: int | None = None,
) -> float:
    """Top-1 accuracy on the same next-character question for both arms.

    Each example is a fixed context of ``block_size - 1`` real characters.
    AR reads the prefix and predicts the next character. Diffusion reads the
    same prefix followed by one mask at the final position and predicts it.
    Neither model sees any character to the right.
    """
    context_len = model.cfg.block_size - 1
    prefix, target = next_char_windows(
        data.region(split), context_len, stride, max_windows=max_windows
    )
    was_training = model.training
    model.eval()
    correct = 0
    total = 0

    for start in range(0, prefix.shape[0], batch_size):
        p = prefix[start : start + batch_size].to(device)
        y = target[start : start + batch_size].to(device)
        if arch == "ar":
            logits = model(p)[0][:, -1, :]
        else:
            mask_col = torch.full(
                (p.shape[0], 1), data.mask_token_id, dtype=torch.long, device=device
            )
            logits = model(torch.cat([p, mask_col], dim=1))[0][:, -1, :]
        logits = block_mask_token(logits, data.mask_token_id)
        pred = logits.argmax(dim=-1)
        correct += int((pred == y).sum().item())
        total += y.numel()

    model.train(was_training)
    return correct / max(total, 1)


@torch.no_grad()
def diffusion_denoise_accuracy(
    model: torch.nn.Module,
    data: CharData,
    split: str,
    rates: tuple[float, ...] = (0.25, 0.5, 0.75),
    device: torch.device | None = None,
    stride: int = 64,
    max_windows: int = 1024,
    batch_size: int = 64,
    seed: int = 0,
) -> dict[str, float]:
    """Native diagnostic: recover masked characters in full 256-token blocks.

    This is not a head-to-head accuracy metric. It measures the diffusion
    model on its own training task at several fixed mask rates.
    """
    device = device or next(model.parameters()).device
    block_size = model.cfg.block_size
    windows = full_block_windows(
        data.region(split), block_size, stride, max_windows=max_windows
    )
    was_training = model.training
    model.eval()
    result: dict[str, float] = {}
    for rate in rates:
        gen = torch.Generator().manual_seed(seed * 1000 + int(round(rate * 1000)))
        mask = torch.rand(windows.shape, generator=gen) < rate
        if not bool(mask.any()):
            continue
        correct = 0
        total = 0
        for start in range(0, windows.shape[0], batch_size):
            w = windows[start : start + batch_size].to(device)
            m = mask[start : start + batch_size].to(device)
            x = w.clone()
            x[m] = data.mask_token_id
            logits, _ = model(x)
            logits = block_mask_token(logits, data.mask_token_id)
            pred = logits.argmax(dim=-1)
            correct += int(((pred == w) & m).sum().item())
            total += int(m.sum().item())
        result[f"{rate:.2f}"] = correct / max(total, 1)
    model.train(was_training)
    return result
