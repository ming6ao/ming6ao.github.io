"""Synthetic tasks for the autoregressive and diffusion comparison.

Both models use the same functions, so both models see the same data.
Each example has a fixed prompt and a fixed answer.

Token layout:
    0..9   digit '0' to '9'
    10     '+'
    11     '='
    12     mask token
"""

from __future__ import annotations

import torch

VOCAB_SIZE = 13
PLUS = 10
EQUALS = 11
MASK = 12
DIGITS = 0

# Split seeds do not depend on the training seed. Every run sees the same data.
SPLIT_SEED = 1234
SPLIT_IDS = {"train": 0, "val": 1, "test": 2}
DEFAULT_SIZES = {"train": 9000, "val": 500, "test": 500}

TOKENS = [str(d) for d in range(10)] + ["+", "=", "#"]


def prompt_len(digits: int) -> int:
    """Length of the prompt region in tokens."""
    return 2 * digits + 2


def answer_len(digits: int) -> int:
    """Length of the answer region in tokens."""
    return digits + 1


def seq_len(digits: int) -> int:
    """Total length of one example in tokens."""
    return prompt_len(digits) + answer_len(digits)


def make_split(
    task: str = "add",
    digits: int = 2,
    split: str = "train",
    size: int | None = None,
    seed: int = SPLIT_SEED,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build one split of the addition task.

    The example "a+b=" is the prompt, and the zero-padded sum is the answer.
    The function returns (prompt, answer) as long tensors.
    The prompt has shape [N, 2 * digits + 2]. The answer has shape [N, digits + 1].
    """
    if task != "add":
        raise ValueError(f"unknown task: {task}")
    if size is None:
        size = DEFAULT_SIZES[split]

    base = 10**digits
    total = base * base
    if size > total:
        raise ValueError(f"split size {size} exceeds {total} possible examples")

    g = torch.Generator().manual_seed(seed * 100 + SPLIT_IDS[split])
    index = torch.randperm(total, generator=g)[:size]
    a = torch.div(index, base, rounding_mode="floor")
    b = index % base

    # Operand digits, most significant first, zero padded to `digits`.
    operand_exps = torch.arange(digits - 1, -1, -1)
    operand_weights = 10**operand_exps
    a_digits = (a[:, None] // operand_weights[None, :]) % 10
    b_digits = (b[:, None] // operand_weights[None, :]) % 10

    # Sum digits, most significant first, zero padded to `digits + 1`.
    sum_exps = torch.arange(digits, -1, -1)
    sum_weights = 10**sum_exps
    total_sum = a + b
    sum_digits = (total_sum[:, None] // sum_weights[None, :]) % 10

    n = size
    prompt = torch.cat(
        [
            a_digits,
            torch.full((n, 1), PLUS, dtype=torch.long),
            b_digits,
            torch.full((n, 1), EQUALS, dtype=torch.long),
        ],
        dim=1,
    )
    answer = sum_digits.to(torch.long)
    return prompt.long(), answer


def render(ids: torch.Tensor) -> str:
    """Turn one token tensor into a string. Mask tokens print as '#'."""
    return "".join(TOKENS[int(i)] for i in ids)
