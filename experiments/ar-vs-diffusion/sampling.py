"""Qualitative samplers adapted from tiny-diffusion.

Both decoders follow upstream v2.0.0:
- AR samples one token at a time from a growing context.
- Diffusion fills a fully masked block in confidence-threshold batches using
  top-k sampling, then moves to the next block.

These functions are for samples and the denoising visualization, not for
latency claims: the AR loop intentionally stays close to upstream and does not
use a KV cache.
"""

from __future__ import annotations

import torch
from torch.nn import functional as F

from data import CharData
from model import block_mask_token


@torch.no_grad()
def sample_ar(
    model: torch.nn.Module,
    data: CharData,
    max_new_tokens: int = 240,
    prompt_len: int = 16,
    prompt: list[int] | None = None,
    temp: float = 0.8,
    seed: int = 0,
) -> dict:
    device = next(model.parameters()).device
    if prompt is None:
        prompt_ids = data.val[:prompt_len].tolist()
    else:
        prompt_ids = list(prompt)
    prompt_len = len(prompt_ids)
    x = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    gen = torch.Generator(device=device).manual_seed(seed)

    was_training = model.training
    model.eval()
    for _ in range(max_new_tokens):
        context = x[:, -model.cfg.block_size :]
        logits, _ = model(context)
        logits = block_mask_token(logits[:, -1, :].float(), data.mask_token_id)
        if temp <= 0:
            next_token = logits.argmax(dim=-1, keepdim=True)
        else:
            probs = F.softmax(logits / temp, dim=-1)
            next_token = torch.multinomial(probs, 1, generator=gen)
        x = torch.cat([x, next_token], dim=1)
    model.train(was_training)
    generated_ids = x[0, prompt_len:].tolist()
    return {
        "prompt": data.decode(prompt_ids),
        "generated": data.decode(generated_ids),
        "steps": max_new_tokens,
        "frames": [],
    }


@torch.no_grad()
def sample_diffusion(
    model: torch.nn.Module,
    data: CharData,
    max_new_tokens: int = 240,
    prompt_len: int = 16,
    prompt: list[int] | None = None,
    temp: float = 0.8,
    confidence_threshold: float = 0.95,
    top_k: int = 2,
    seed: int = 0,
    collect_frames: bool = False,
) -> dict:
    device = next(model.parameters()).device
    if prompt is None:
        prompt_ids = data.val[:prompt_len].tolist()
    else:
        prompt_ids = list(prompt)
    block_size = model.cfg.block_size
    prompt_len = len(prompt_ids)
    if prompt_len >= block_size:
        raise ValueError("prompt_len must be smaller than block_size")

    gen = torch.Generator(device=device).manual_seed(seed)
    all_tokens = list(prompt_ids)
    total_steps = 0
    frames: list[dict] = []
    block_idx = 0

    was_training = model.training
    model.eval()
    while len(all_tokens) - len(prompt_ids) < max_new_tokens:
        block_idx += 1
        remaining_new = max_new_tokens - (len(all_tokens) - len(prompt_ids))
        block_len = min(block_size - prompt_len, remaining_new)
        x = torch.full((1, block_size), data.mask_token_id, dtype=torch.long, device=device)
        x[0, :prompt_len] = torch.tensor(all_tokens[-prompt_len:], device=device)
        masked = torch.zeros(1, block_size, dtype=torch.bool, device=device)
        masked[0, prompt_len : prompt_len + block_len] = True

        if collect_frames:
            frames.append(
                {
                    "block": block_idx,
                    "step": 0,
                    "remaining": block_len,
                    "generated_ids": [data.mask_token_id] * block_len,
                }
            )

        while bool(masked.any()):
            total_steps += 1
            logits, _ = model(x)
            logits = block_mask_token(logits.float(), data.mask_token_id)
            probs = F.softmax(logits / temp, dim=-1)
            top_k_probs, top_k_indices = torch.topk(probs, k=top_k, dim=-1)
            confidences = top_k_probs.sum(dim=-1)

            decode_mask = (confidences >= confidence_threshold) & masked
            if not bool(decode_mask.any()):
                masked_conf = torch.where(
                    masked, confidences, torch.tensor(float("-inf"), device=device)
                )
                decode_mask = torch.zeros_like(masked)
                decode_mask.view(-1)[masked_conf.argmax()] = True

            top_k_norm = top_k_probs / top_k_probs.sum(dim=-1, keepdim=True)
            sampled_k = torch.multinomial(
                top_k_norm.view(-1, top_k), 1, generator=gen
            ).view(1, block_size)
            sampled = torch.gather(top_k_indices, -1, sampled_k.unsqueeze(-1)).squeeze(-1)
            x = torch.where(decode_mask, sampled, x)
            masked = masked & ~decode_mask

            if collect_frames:
                frames.append(
                    {
                        "block": block_idx,
                        "step": total_steps,
                        "remaining": int(masked.sum().item()),
                        "generated_ids": x[0, prompt_len : prompt_len + block_len]
                        .cpu()
                        .tolist(),
                    }
                )
        all_tokens.extend(x[0, prompt_len : prompt_len + block_len].tolist())

    model.train(was_training)
    generated_ids = all_tokens[len(prompt_ids) :]
    return {
        "prompt": data.decode(prompt_ids),
        "generated": data.decode(generated_ids),
        "steps": total_steps,
        "tokens_per_step": len(generated_ids) / max(total_steps, 1),
        "frames": frames,
    }
