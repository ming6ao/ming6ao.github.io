"""Shared transformer backbone for the AR and diffusion character models.

Architecture follows nathanrs/tiny-diffusion: RoPE, QK RMSNorm, functional
RMSNorm, a squared-ReLU MLP, and untied input/output embeddings. Subclasses
only implement ``compute_loss`` and set ``causal``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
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
    return F.rms_norm(x, (x.size(-1),))


def apply_rotary_emb(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    d = x.shape[3] // 2
    x1, x2 = x[..., :d], x[..., d:]
    return torch.cat([x1 * cos + x2 * sin, x1 * (-sin) + x2 * cos], 3).to(x.dtype)


def block_mask_token(logits: torch.Tensor, mask_token_id: int) -> torch.Tensor:
    index = torch.tensor([mask_token_id], device=logits.device)
    return logits.index_fill(-1, index, float("-inf"))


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
        return x + self.mlp(norm(x))


class Transformer(nn.Module, ABC):
    """Shared transformer trunk for autoregressive and diffusion models.

    Subclasses set :attr:`causal` and implement :meth:`compute_loss`.

    Contract:
        ``causal``: ``True`` uses causal self-attention for next-token
            prediction; ``False`` uses full bidirectional attention for masked
            diffusion.
        ``forward(idx, targets=None, mask=None)``: returns ``(logits, None)``
            when ``targets`` is omitted, otherwise returns ``(logits, loss)``
            from :meth:`compute_loss`.
        ``logits`` and ``targets``: ``logits`` has shape
            ``(batch, block_size, vocab_size)``; ``targets`` has shape
            ``(batch, block_size)`` and holds clean token ids.
        ``mask``: optional boolean tensor of shape ``(batch, block_size)``
            forwarded unchanged to :meth:`compute_loss`. ``True`` marks input
            positions replaced by ``mask_token_id`` that should contribute to
            the loss. Autoregressive training passes ``None``; masked diffusion
            training passes the mask returned by the model module's
            ``sample_diffusion_mask``.
    """

    causal = False

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.mask_token_id = cfg.vocab_size - 1

        self.token_emb = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        cos, sin = self._rotary(cfg.block_size * 2)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        self.blocks = nn.ModuleList(
            [Block(cfg, self.causal) for _ in range(cfg.n_layer)]
        )
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, 0.0, 0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)

    def _rotary(self, seq_len: int, base: float = 10000.0):
        device = self.token_emb.weight.device
        head_dim = self.cfg.head_dim
        channels = torch.arange(0, head_dim, 2, dtype=torch.float32, device=device)
        freqs = torch.outer(
            torch.arange(seq_len, dtype=torch.float32, device=device),
            1.0 / base ** (channels / head_dim),
        )
        cos, sin = freqs.cos(), freqs.sin()
        return cos[None, :, None, :], sin[None, :, None, :]

    def forward_logits(self, idx: torch.Tensor) -> torch.Tensor:
        _, t = idx.size()
        if t > self.cfg.block_size:
            raise ValueError(f"sequence length {t} exceeds block_size {self.cfg.block_size}")
        x = norm(self.token_emb(idx))
        cos_sin = (self.cos[:, :t], self.sin[:, :t])
        for block in self.blocks:
            x = block(x, cos_sin)
        return self.lm_head(norm(x))

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
        mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Return logits, and ``(logits, loss)`` when targets are provided."""
        logits = self.forward_logits(idx)
        if targets is None:
            return logits, None
        return self.compute_loss(logits, targets, mask)

    @abstractmethod
    def compute_loss(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(logits, scalar_loss)`` for targets and optional mask.

        Implementations returning mask-weighted loss must include only
        positions where ``mask`` is ``True``. Use
        ``block_mask_token(logits, self.mask_token_id)`` so the reserved mask
        symbol can never be predicted. Autoregressive subclasses should expect
        ``mask=None``; diffusion subclasses require a boolean mask.
        """
        raise NotImplementedError


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def build_model_from_classes(cfg, arch, classes, seed=None) -> Transformer:
    """Instantiate an arm by name, seeding both arms identically if asked."""
    if arch not in classes:
        raise ValueError(f"unknown arch: {arch}")
    if seed is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    return classes[arch](cfg)
