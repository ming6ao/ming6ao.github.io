"""Model-FLOP and MFU accounting for the tiny-diffusion comparison.

Only matrix-multiply FLOPs in the transformer and output head are counted:
QKV/output projections, MLP projections, attention QK^T and AV, and the LM
head. Backward is counted as twice the forward matmul cost. Softmax, norm,
RoPE, elementwise ops, optimizer work, and data movement are excluded.

The attention term matters here: at T=256 the bidirectional arm performs
about twice the attention work of the causal arm, which a 6ND estimate misses.
"""

from __future__ import annotations

from model import ModelConfig


def forward_flops_per_step(cfg: ModelConfig, batch_size: int, causal: bool) -> int:
    """Forward matmul FLOPs for one batch of ``block_size`` tokens."""
    b = batch_size
    t = cfg.block_size
    d = cfg.n_embd
    n_layer = cfg.n_layer
    vocab = cfg.vocab_size

    # Per layer, per token: QKV (6 d^2) + output (2 d^2) + MLP (16 d^2).
    linear_per_layer = 24 * b * t * d * d
    lm_head = 2 * b * t * d * vocab

    if causal:
        # T(T+1)/2 active pairs, two matmuls (QK^T and AV), two ops per MAC.
        attention_per_layer = 2 * b * t * (t + 1) * d
    else:
        attention_per_layer = 4 * b * t * t * d

    return n_layer * (linear_per_layer + attention_per_layer) + lm_head


def train_flops_per_step(cfg: ModelConfig, batch_size: int, arch: str) -> int:
    """Forward + backward model FLOPs for one optimizer step."""
    if arch not in ("ar", "diffusion"):
        raise ValueError(f"unknown arch: {arch}")
    return 3 * forward_flops_per_step(cfg, batch_size, causal=(arch == "ar"))


def mfu(flops: float, seconds: float, peak_tflops: float | None) -> float | None:
    """Model FLOP/s divided by peak hardware FLOP/s."""
    if not peak_tflops or seconds <= 0:
        return None
    return flops / (seconds * peak_tflops * 1e12)
