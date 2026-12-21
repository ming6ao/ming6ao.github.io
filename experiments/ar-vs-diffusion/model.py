"""The shared character transformer, adapted from tiny-diffusion.

The architecture follows nathanrs/tiny-diffusion v2.0.0:
RoPE, QK RMSNorm, functional RMSNorm, a ReLU-squared MLP, and untied
input/output embeddings. ``GPT`` and ``Diffusion`` share the transformer trunk
and differ only in the attention mask and in how the loss is applied.

Upstream source: https://github.com/nathanrs/tiny-diffusion
Pinned commit: 667853bc829192637ef932692f32aa82b6f09b5a (MIT license).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
from torch.nn import functional as F


@dataclass
class ModelConfig:
    vocab_size: int
    block_size: int = 256
    n_embd: int = 384
    n_head: int = 6
    n_layer: int = 6
    dropout: float = 0.0

    def __post_init__(self) -> None:
        if self.n_embd % self.n_head != 0:
            raise ValueError("n_embd must be divisible by n_head")
        self.head_dim = self.n_embd // self.n_head

    def to_dict(self) -> dict:
        return asdict(self)


def norm(x: torch.Tensor) -> torch.Tensor:
    """Functional RMSNorm without learnable parameters, as in upstream."""
    return F.rms_norm(x, (x.size(-1),))


def apply_rotary_emb(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    assert x.ndim == 4
    d = x.shape[3] // 2
    x1, x2 = x[..., :d], x[..., d:]
    y1 = x1 * cos + x2 * sin
    y2 = x1 * (-sin) + x2 * cos
    return torch.cat([y1, y2], 3).to(x.dtype)


def block_mask_token(logits: torch.Tensor, mask_token_id: int) -> torch.Tensor:
    """Prevent a model from predicting the reserved mask symbol."""
    return logits.index_fill(-1, torch.tensor([mask_token_id], device=logits.device), float("-inf"))


class MultiHeadAttention(nn.Module):
    def __init__(self, cfg: ModelConfig, causal: bool) -> None:
        super().__init__()
        self.n_head = cfg.n_head
        self.head_dim = cfg.head_dim
        self.dropout = cfg.dropout
        self.causal = causal
        self.c_q = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)
        self.c_k = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)
        self.c_v = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)
        self.c_proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)

    def forward(self, x: torch.Tensor, cos_sin: tuple[torch.Tensor, torch.Tensor]):
        b, t, _ = x.size()
        q = self.c_q(x).view(b, t, self.n_head, self.head_dim)
        k = self.c_k(x).view(b, t, self.n_head, self.head_dim)
        v = self.c_v(x).view(b, t, self.n_head, self.head_dim)

        cos, sin = cos_sin
        q, k = apply_rotary_emb(q, cos, sin), apply_rotary_emb(k, cos, sin)
        q, k = norm(q), norm(k)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)

        y = F.scaled_dot_product_attention(
            q,
            k,
            v,
            is_causal=self.causal,
            dropout_p=self.dropout if self.training else 0.0,
        )
        y = y.transpose(1, 2).contiguous().view(b, t, -1)
        return self.c_proj(y)


class MLP(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.c_fc = nn.Linear(cfg.n_embd, 4 * cfg.n_embd, bias=False)
        self.c_proj = nn.Linear(4 * cfg.n_embd, cfg.n_embd, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.c_proj(F.relu(self.c_fc(x)).square())


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig, causal: bool) -> None:
        super().__init__()
        self.attn = MultiHeadAttention(cfg, causal)
        self.mlp = MLP(cfg)

    def forward(self, x: torch.Tensor, cos_sin) -> torch.Tensor:
        x = x + self.attn(norm(x), cos_sin)
        x = x + self.mlp(norm(x))
        return x


class Transformer(nn.Module):
    """Shared transformer trunk; subclasses choose the mask and loss."""

    causal = False

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.mask_token_id = cfg.vocab_size - 1

        self.token_emb = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.rotary_seq_len = cfg.block_size * 2
        cos, sin = self._precompute_rotary_embeddings(self.rotary_seq_len)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        self.blocks = nn.ModuleList(
            [Block(cfg, self.causal) for _ in range(cfg.n_layer)]
        )
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def _precompute_rotary_embeddings(self, seq_len: int, base: float = 10000.0):
        device = self.token_emb.weight.device
        head_dim = self.cfg.head_dim
        channel_range = torch.arange(0, head_dim, 2, dtype=torch.float32, device=device)
        inv_freq = 1.0 / (base ** (channel_range / head_dim))
        t = torch.arange(seq_len, dtype=torch.float32, device=device)
        freqs = torch.outer(t, inv_freq)
        cos, sin = freqs.cos(), freqs.sin()
        return cos[None, :, None, :], sin[None, :, None, :]

    def forward_logits(self, idx: torch.Tensor) -> torch.Tensor:
        b, t = idx.size()
        if t > self.cfg.block_size:
            raise ValueError(f"sequence length {t} exceeds block_size {self.cfg.block_size}")
        x = norm(self.token_emb(idx))
        cos_sin = (self.cos[:, :t], self.sin[:, :t])
        for block in self.blocks:
            x = block(x, cos_sin)
        x = norm(x)
        return self.lm_head(x)  # (B, T, V); computed at every position


class GPT(Transformer):
    """Causal language model: next-character cross-entropy at every position."""

    causal = True

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
        mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        logits = self.forward_logits(idx)
        if targets is None:
            return logits, None
        # Upstream gpt.py has no mask token. The shared vocabulary adds one
        # reserved row, so block it from the softmax to keep AR identical to
        # the 65-character model.
        logits = block_mask_token(logits, self.mask_token_id)
        loss = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]), targets.reshape(-1)
        )
        return logits, loss


class Diffusion(Transformer):
    """Bidirectional masked-token model: cross-entropy on masked positions."""

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
        mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        logits = self.forward_logits(idx)
        if targets is None:
            return logits, None
        if mask is None:
            raise ValueError("diffusion loss requires a mask")
        per_token = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]),
            targets.reshape(-1),
            reduction="none",
        )
        # Upstream loss: mean CE over all masked tokens in the batch.
        mask_flat = mask.reshape(-1)
        loss = (per_token * mask_flat).sum() / mask_flat.sum().clamp(min=1)
        return logits, loss


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def build_model(cfg: ModelConfig, arch: str, seed: int | None = None) -> Transformer:
    """Build one arm. With a seed, both arms start from identical weights."""
    classes = {"ar": GPT, "diffusion": Diffusion}
    if arch not in classes:
        raise ValueError(f"unknown arch: {arch}")
    if seed is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    return classes[arch](cfg)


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
