"""Tiny Shakespeare character data and deterministic batch sampling.

The text and tokenizer follow nathanrs/tiny-diffusion. The upstream 90/10
train/validation split is extended with a disjoint 5% test region. Training
windows are sampled from the training region only; evaluation uses fixed,
non-overlapping-by-stride windows so every run sees the same examples.
"""

from __future__ import annotations

import hashlib
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
CACHE_DIR = HERE / ".cache"
DATA_URL = (
    "https://github.com/nathanrs/tiny-diffusion/releases/download/v2.0.0/data.txt"
)
DATA_SHA256 = "86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed"
MASK_CHAR = "_"


def ensure_data(path: str | Path | None = None) -> Path:
    """Return the Tiny Shakespeare file, downloading and checking it if needed."""
    target = Path(path) if path else CACHE_DIR / "data.txt"
    if target.exists():
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading Tiny Shakespeare to {target} ...", flush=True)
    urllib.request.urlretrieve(DATA_URL, target)
    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    if digest != DATA_SHA256:
        target.unlink(missing_ok=True)
        raise RuntimeError(
            f"data.txt checksum mismatch: got {digest}, expected {DATA_SHA256}"
        )
    return target


@dataclass
class CharData:
    chars: list[str]
    stoi: dict[str, int]
    itos: list[str]
    mask_token_id: int
    train: torch.Tensor
    val: torch.Tensor
    test: torch.Tensor
    train_range: tuple[int, int]
    val_range: tuple[int, int]
    test_range: tuple[int, int]
    total_chars: int

    @property
    def vocab_size(self) -> int:
        return len(self.itos)

    def encode(self, text: str) -> list[int]:
        return [self.stoi[ch] for ch in text]

    def decode(self, ids) -> str:
        return "".join(self.itos[int(i)] for i in ids)

    def region(self, split: str) -> torch.Tensor:
        if split == "train":
            return self.train
        if split == "val":
            return self.val
        if split == "test":
            return self.test
        raise ValueError(f"unknown split: {split}")


def load_data(data_path: str | Path | None = None) -> CharData:
    path = ensure_data(data_path)
    text = path.read_text(encoding="utf-8")
    base_chars = sorted(set(text))
    if MASK_CHAR in base_chars:
        raise ValueError(f"mask character {MASK_CHAR!r} occurs in the text")
    chars = base_chars + [MASK_CHAR]
    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = list(chars)
    mask_token_id = stoi[MASK_CHAR]
    assert mask_token_id == len(chars) - 1

    ids = torch.tensor([stoi[ch] for ch in text], dtype=torch.long)
    n = ids.numel()
    n_train = int(0.90 * n)
    n_val = int(0.05 * n)
    train = ids[:n_train]
    val = ids[n_train : n_train + n_val]
    test = ids[n_train + n_val :]
    return CharData(
        chars=chars,
        stoi=stoi,
        itos=itos,
        mask_token_id=mask_token_id,
        train=train,
        val=val,
        test=test,
        train_range=(0, n_train),
        val_range=(n_train, n_train + n_val),
        test_range=(n_train + n_val, n),
        total_chars=n,
    )


def sample_train_batch(
    data: CharData,
    arch: str,
    batch_size: int,
    block_size: int,
    data_gen: torch.Generator,
    noise_gen: torch.Generator | None,
    device: torch.device,
    mask_fn=None,
):
    """Sample one paired training batch.

    The same seed gives the same context offsets to both arms. Only the
    diffusion arm consumes the noise generator.
    """
    region = data.train
    high = region.numel() - block_size
    if high <= 0:
        raise ValueError("training region is shorter than block_size")
    starts = torch.randint(0, high, (batch_size,), generator=data_gen)
    x = torch.stack([region[i : i + block_size] for i in starts])

    if arch == "ar":
        y = torch.stack([region[i + 1 : i + block_size + 1] for i in starts])
        return x.to(device), y.to(device), None

    if arch != "diffusion":
        raise ValueError(f"unknown arch: {arch}")
    if noise_gen is None:
        raise ValueError("diffusion sampling requires a noise generator")
    if mask_fn is None:
        import model as model_module

        mask_fn = model_module.sample_diffusion_mask
    mask = mask_fn(batch_size, block_size, noise_gen, device)
    if (
        not isinstance(mask, torch.Tensor)
        or mask.shape != (batch_size, block_size)
        or mask.dtype != torch.bool
    ):
        raise ValueError(
            "sample_diffusion_mask must return a boolean tensor of shape "
            f"({batch_size}, {block_size})"
        )
    mask = mask.to(device=device)
    x_noised = x.to(device).clone()
    x_noised[mask] = data.mask_token_id
    return x_noised, x.to(device), mask


def next_char_windows(
    region: torch.Tensor, context_len: int, stride: int, max_windows: int | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fixed (prefix, target) windows for common next-character accuracy.

    Each prefix has ``context_len`` real characters and target is the next
    character after it.
    """
    if region.numel() <= context_len:
        raise ValueError("split is shorter than the evaluation context")
    starts = list(range(0, region.numel() - context_len, stride))
    if max_windows is not None:
        starts = starts[:max_windows]
    idx = torch.tensor(starts, dtype=torch.long)
    offsets = torch.arange(context_len + 1)
    windows = region[idx[:, None] + offsets[None, :]]
    return windows[:, :-1], windows[:, -1]


def full_block_windows(
    region: torch.Tensor, block_size: int, stride: int, max_windows: int | None = None
) -> torch.Tensor:
    """Fixed full-length blocks used for diffusion native denoising eval."""
    if region.numel() <= block_size:
        raise ValueError("split is shorter than block_size")
    starts = list(range(0, region.numel() - block_size + 1, stride))
    if max_windows is not None:
        starts = starts[:max_windows]
    idx = torch.tensor(starts, dtype=torch.long)
    offsets = torch.arange(block_size)
    return region[idx[:, None] + offsets[None, :]]
