---
title: "Bitwise Determinism in LLM Inference: From Non-Associativity to KL0"
author: Ming Gao
pubDatetime: 2026-12-15T15:20:00-08:00
status: published
tags:
  - numerics
  - determinism
  - inference
  - training
  - rl
description: "Why identical LLM requests produce different bits, where train-inference mismatch comes from, how reduction order, KV scheduling, and sampling keys can be made invariant, and what KL0 does and does not guarantee."
---

Ask a language model the same question twice at temperature zero and you may get two answers. That is surprising because greedy decoding is not supposed to sample. [Thinking Machines Lab](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/) found that 1,000 greedy completions from one model produced 80 distinct outputs. The outputs agreed for 102 tokens, then diverged: 992 completions said “Queens, New York” and 8 said “New York City.” After replacing the relevant inference kernels with batch-invariant versions, all 1,000 completions were identical.

The usual explanation is that GPUs are parallel, parallel reductions happen in an unpredictable order, and floating-point addition is not associative. Every clause is true, but the conclusion is misleading. Run the same matrix multiplication on the same tensors with the same shape a thousand times and you will usually get the same bits a thousand times. Whatever makes the _server_ nondeterministic has to vary between requests, even when the user's prompt does not.

The short answer is that the arithmetic program changes. Floating-point addition has no canonical order, and an inference engine chooses an order at several levels: inside each kernel, across co-batched requests, across chunks of a sequence, across devices, and between the trainer and the sampler. A small change in any of those choices can change the last bits of an activation, which can eventually change a token.

This post works through each source of variation and the invariant that removes it. The core arithmetic mechanisms are illustrated with small NumPy and PyTorch programs that run on CPU. The programs isolate the arithmetic; they are not models of a particular cuBLAS or FlashAttention kernel. The larger systems evidence comes from the [batch-invariant kernels](https://github.com/thinking-machines-lab/batch_invariant_ops) work and from [Tinker's KL0 report](https://thinkingmachines.ai/news/zero-train-inference-mismatch/).

## What does determinism mean?

A result is always deterministic relative to a list of inputs. If the list omits the batch size, the kernel version, or the number of GPUs, then changing one of those produces a “different input” by definition. That is technically true and operationally useless.

Write a request as $r$, the weights as $\theta$, and the physical execution schedule as $s$. The schedule includes the batch shape and composition, padding, kernel selection, reduction splits, sequence chunking, KV-cache layout, and parallel topology. An inference engine is **request-deterministic** when

$$
F(r, \theta; s) \;\text{ is bitwise identical for every valid schedule } s.
$$

The user controls $r$ and $\theta$. The user does not control $s$. Making $s$ disappear from the output is the engineering problem.

It helps to separate several contracts that are often conflated:

| Contract                         | What may change                                                    | What must stay bitwise identical                  |
| -------------------------------- | ------------------------------------------------------------------ | ------------------------------------------------- |
| Run-to-run determinism           | Timing and thread interleaving for a fixed kernel and shape        | Outputs of repeated executions                    |
| Batch invariance                 | Batch size, neighbors, padding, position within the batch          | Each request's result                             |
| Request invariance               | Prefill/decode split, chunk sizes, prefix-cache hits, KV placement | Each request's result                             |
| Topology invariance              | Tensor, pipeline, context, and expert parallelism                  | Each request's result                             |
| Train–inference identity, or KL0 | Whether the trainer or the sampler is running                      | Log-probabilities for the same weights and tokens |
| Cross-platform reproducibility   | Hardware, driver, compiler, library version                        | Everything, including the last bit                |

This post uses **full determinism** to mean request determinism plus fixed-environment KL0: the output depends on the prompt, weights, declared precision, and sampler key, but not on load, scheduling, cache state, parallelism, or which of the two stacks computed the forward pass. Cross-platform bitwise identity is a stronger contract, discussed at the end.

KL0 needs a careful definition. In reinforcement learning, the sampler generates a token $y$ from its distribution, and the trainer assigns that token a probability when forming the loss. Let $p = \pi_{\mathrm{trainer}}(\cdot \mid x)$ and $q = \pi_{\mathrm{sampler}}(\cdot \mid x)$ be the two next-token distributions. Their divergence is

$$
D_{\mathrm{KL}}(p \,\|\, q) = \sum_v p(v)\,\log\frac{p(v)}{q(v)}.
$$

For the sampled token $y$, the log-ratio used in an importance weight is $\log p(y \mid x) - \log q(y \mid x)$; the KL is its expectation over tokens drawn from $p$. [Zero train-inference mismatch](https://thinkingmachines.ai/news/zero-train-inference-mismatch/) means $p = q$ for the same weights and input tokens, under a matched numerical configuration and to a stronger standard than an ordinary tolerance: the sampler and trainer produce bitwise-identical log-probabilities, so the true divergence is exactly zero. KL0 does not remove sampling randomness or asynchronous policy lag, so it does not imply identical sampled token sequences when the two sides draw from different keys or weight versions.

> [!IMPORTANT]
> A bitwise comparison answers “did these executions run the same numerical program?” It does not answer “is that program correct?” A shared bug or a wrong model equation can be perfectly deterministic. Determinism tests and accuracy tests are both necessary.

## Root cause 1: floating point has no canonical sum

Floating-point numbers have a fixed number of significant bits. Adding a small number to a large one shifts the small number's bits to the right, and some of them fall off. The rounding error depends on the size of the running total, so it depends on the order of additions.

In float32, the spacing between representable numbers at $2^{24} = 16{,}777{,}216$ is 2. The value $1$ is half a unit in the last place, exactly halfway between two representable neighbors, and ties round to the even significand. Adding 1 to $2^{24}$ therefore rounds back to $2^{24}$.

```python
import numpy as np

x = np.array([2**24, 1.0, -2**24], dtype=np.float32)

left = np.float32(np.float32(x[0] + x[1]) + x[2])
right = np.float32(x[0] + np.float32(x[1] + x[2]))
exact = np.float64(x[0]) + np.float64(x[1]) + np.float64(x[2])

for name, value in [("left", left), ("right", right), ("exact", exact)]:
    value32 = np.float32(value)
    print(f"{name:5s}: {float(value):4.1f}  bits={value32.view(np.uint32):#010x}")
```

Output:

```text
left :  0.0  bits=0x00000000
right:  1.0  bits=0x3f800000
exact:  1.0  bits=0x3f800000
```

The left grouping loses the 1. In the right grouping, $1 + (-2^{24}) = -16{,}777{,}215$; its magnitude is below $2^{24}$, so it is exactly representable, and adding it to $2^{24}$ gives exactly 1. Both are valid float32 evaluations. The exact sum is 1, but “the exact sum” is not what the hardware returns. The hardware returns the result of a particular sequence of roundings.

This is why a neural network's mathematical specification is not a numerical specification. Matrix multiplication, layer normalization, softmax, and attention all contain reductions, and every reduction needs a summation policy. The policy might be left-to-right, pairwise, blocked, or a hardware-specific tensor-core tree. Two policies generally produce different bits, and they can legitimately differ in accuracy as well.

A float64 reference is useful here, but for a different purpose. It tells us how far an answer is from a more accurate one. It does not nominate a winner between two float32 orders. A deterministic system can use a less accurate order as long as it uses that order everywhere.

Non-associativity is a precondition, not nondeterminism by itself. A fixed-shape kernel that always adds in the same order is deterministic even though another order would produce different bits. The problem begins when the execution schedule chooses the order, which is the subject of the next section.

> [!NOTE]
> More precision narrows the differences between orders. It does not remove the need to specify an order. A deterministic float32 kernel is preferable to a non-deterministic float64 kernel when the contract is bitwise reproducibility.

## Root cause 2: the kernel chooses the reduction order

If the order were written in the model definition, the problem would end here. It is not. The order is chosen at runtime by kernels and libraries, often to fill the available hardware.

A matrix multiplication partitions its output into tiles. Each tile may keep the entire reduction over $K$ inside one compute unit, or split $K$ across units and combine partial results. Split-K is attractive when the output is small and the machine needs more parallelism, which is exactly the low-batch inference regime. The number and size of splits can change with the number of rows $M$, and the combine step adds the partials in another order. Stream-K goes further: it divides the reduction differently for different output tiles, so the numerics can depend on an element's position in the batch, not just on the batch size.

Normalization has the same behavior in miniature. With many rows, the natural strategy is to assign one row to a core and reduce that row entirely within the core. Add or remove rows and the core assignment changes, but each row's order can remain the same. Drop to a small batch, though, and the kernel may split one row across several cores to use the machine. Now the row's reduction tree has changed because unrelated requests were absent.

Some kernels use atomic additions or dynamic work queues, which can change the result from one run to the next. These are real sources of nondeterminism, particularly in backward passes, scatter operations, and expert dispatch. They are not the main explanation for the ordinary forward pass: the forward pass of a transformer mostly has enough batch or output parallelism to avoid atomics, and its kernels are typically repeatable for fixed shapes. The more common failure is not run-to-run randomness but shape-dependent determinism.

The same issue appears across devices. Tensor parallelism changes GEMM shapes and adds partial-sum reductions. Context parallelism splits attention across a sequence and combines partial softmax states; the combine order depends on the number of shards. Expert parallelism adds an all-to-all and a weighted combine whose order depends on routing and placement. A kernel can be perfectly deterministic within each configuration and still produce different bits when the configuration changes.

### A toy split reduction

The program below models the scheduling decision directly. A row of 512 float32 values is reduced with more partial sums when the batch is small, as a load balancer might do to occupy idle cores. A second version always reduces fixed-size blocks in a fixed order, regardless of batch size.

```python
import torch

def split_sum(x, splits):
    bounds = [i * x.numel() // splits for i in range(splits + 1)]
    parts = torch.stack([x[bounds[i] : bounds[i + 1]].sum() for i in range(splits)])
    return parts.sum()

def scheduled_rows(x):
    splits = max(1, 8 // x.shape[0])  # a toy load-balancing policy
    return torch.stack([split_sum(row, splits) for row in x])

BLOCK = 32

def canonical_sum(x):
    pad = (-x.numel()) % BLOCK
    if pad:
        x = torch.cat([x, x.new_zeros(pad)])
    blocks = x.view(-1, BLOCK).sum(dim=1)
    total = blocks[0]
    for value in blocks[1:]:
        total = total + value
    return total

def canonical_rows(x):
    return torch.stack([canonical_sum(row) for row in x])

def bits(x):
    return x.contiguous().view(torch.int32)

torch.manual_seed(3)
row = torch.randn(512, dtype=torch.float32) * torch.logspace(-3, 3, 512)
batch = torch.stack([row, torch.zeros_like(row), torch.zeros_like(row), torch.zeros_like(row)])

alone = scheduled_rows(row[None, :])[0]
co_batched = scheduled_rows(batch)[0]
print("scheduled:", bits(alone).item(), bits(co_batched).item(), torch.equal(alone, co_batched))

fixed_alone = canonical_rows(row[None, :])[0]
fixed_batched = canonical_rows(batch)[0]
print("canonical:", bits(fixed_alone).item(), bits(fixed_batched).item(), torch.equal(fixed_alone, fixed_batched))
```

Output on a CPU build:

```text
scheduled: 1159394921 1159394922 False
canonical: 1159394926 1159394926 True
```

The exact integers depend on the PyTorch build and CPU. The property does not: the scheduled row changes bits when three zero rows join the batch, because its 512-element sum is split into eight pieces instead of two. The canonical row is unchanged because its arithmetic is a function of the row alone: fixed 32-element blocks, combined left to right. It does not use the eight cores as efficiently when the batch is one, which is the trade-off. The toy varies batch size only; stream-K can make the result depend even on where a row sits within the same batch.

This is the idea behind [batch-invariant kernels](https://github.com/thinking-machines-lab/batch_invariant_ops): use a fixed arithmetic schedule for a given reduction domain. For a fixed-length reduction, that can mean a fixed tree or a fixed block decomposition with a fixed combine order. When the reduction domain itself can grow, as it does for attention, the policy needs a fixed block width so the per-block arithmetic stays fixed. The next section takes up that case.

Moving from batch invariance to topology invariance requires the same discipline for collectives and attention combines. A fixed logical reduction tree has to survive being cut across devices, or the partial results have to be gathered and combined in a canonical order. A deterministic collective algorithm is part of the numerical contract.

> [!TIP]
> The invariant is not “always use eight splits.” It is “the reduction tree for a logical element is a function only of that element's reduction domain.” Batch size, batch position, and unrelated requests are not part of that domain.

## Root cause 3: batching and sequence scheduling change the shapes

A request does not arrive as a fixed tensor. It arrives as tokens, and the engine decides how many tokens to process together.

During prefill, many prompt tokens are processed at once. During decode, usually one token per request is processed, alongside tokens from other requests. Chunked prefill cuts a long prompt into pieces so that decode steps can interleave. Prefix caching reuses work for a shared prompt. Preemption may evict blocks and recompute them later. Each choice changes the shapes and the boundaries of the kernels.

Padding is part of this. Extra padded rows do not enter a per-token reduction, but padding a sequence from 700 to 768 positions can change a sequence-axis reduction or mask geometry. Even zero entries can change the grouping of a fixed tree if they are included in it. More often, the larger shape causes the library to choose a different kernel or tile for all rows. Left padding can also shift position IDs if the model does not receive explicit positions. The result for a request must not depend on which slot it occupies or how much empty space surrounds it.

Attention is the hardest case because it combines a reduction over feature vectors with a reduction over the sequence. An online softmax or FlashAttention-style kernel processes keys and values in blocks, maintaining a running maximum $m$, denominator $\ell$, and unnormalized output $o$. When a new block arrives, the old state is rescaled:

$$
\begin{aligned}
m_{\text{new}} &= \max(m, \max_j s_j), \\
\alpha &= e^{m - m_{\text{new}}}, \\
\ell_{\text{new}} &= \alpha \ell + \sum_j e^{s_j - m_{\text{new}}}, \\
o_{\text{new}} &= \alpha o + \sum_j e^{s_j - m_{\text{new}}} v_j.
\end{aligned}
$$

This is mathematically the same softmax as one pass over all keys. In floating point it is a particular order of rescaling and accumulation. If prefill uses 128-token KV blocks and decode uses 16-token blocks, or if a cached prefix is normalized separately from the new suffix, the same query gets different roundings. FlashDecoding's split-KV strategy adds two further choices: how many pieces to cut the KV cache into, and how long each piece becomes. Both can depend on sequence length and current load. A fixed piece size keeps each piece's arithmetic stable as the sequence grows, and the partial results still have to be merged in a fixed order.

In the [Thinking Machines experiments](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/), the fix had two parts. First, update the KV cache and page table before attention so that keys and values are laid out consistently regardless of how many tokens are new. Second, use fixed-size KV splits so that a query's reduction order does not depend on how much of the sequence has already been processed. The complete policy also fixes the tile shapes in the attention kernel.

### A toy causal attention

The next program uses one query head and specifies blocks by their absolute token positions. It makes two comparisons. First, the same query is evaluated with 32-token “prefill” blocks and with 16-token “decode” blocks. Second, a 96-token sequence is reached after a 74-token cached prefix. The cache and the new suffix are each cut into 16-token blocks starting from their own beginning, so a block boundary falls at token 74. That is what an engine does if it reduces the cached prefix separately from the suffix. After updating the KV cache first, the suffix occupies its normal place in the absolute 16-token grid instead.

```python
import math
import torch

torch.manual_seed(0)
T, D = 96, 16
Q = torch.randn(T, D, dtype=torch.float32)
K = torch.randn(T, D, dtype=torch.float32)
V = torch.randn(T, D, dtype=torch.float32)
scale = 1.0 / math.sqrt(D)

def blocked(n, block, offset=0):
    starts = range(offset, n, block)
    return [(s, min(s + block, n)) for s in starts]

def attn_one(q, K, V, q_pos, blocks):
    m = torch.tensor(float("-inf"), dtype=torch.float32)
    denom = torch.tensor(0.0, dtype=torch.float32)
    acc = torch.zeros_like(q)
    for start, end in blocks:
        if start > q_pos:
            break
        scores = (q @ K[start:end].T) * scale
        allowed = torch.arange(start, end) <= q_pos
        scores = scores.masked_fill(~allowed, float("-inf"))
        m_new = torch.maximum(m, scores.max())
        alpha = torch.exp(m - m_new)
        p = torch.exp(scores - m_new)
        denom = denom * alpha + p.sum()
        acc = acc * alpha + p @ V[start:end]
        m = m_new
    return acc / denom

t = 83
prefill = attn_one(Q[t], K, V, t, blocked(T, 32))
decode = attn_one(Q[t], K, V, t, blocked(T, 16))
print("prefill vs decode block size:", torch.equal(prefill, decode))
print("max abs difference:", (prefill - decode).abs().max().item())

canonical = attn_one(Q[t], K, V, t, blocked(T, 16))
cache_then_suffix = blocked(74, 16) + blocked(T, 16, offset=74)
split = attn_one(Q[t], K, V, t, cache_then_suffix)
print("cache restart at token 74:", torch.equal(split, canonical))
print("max abs difference:", (split - canonical).abs().max().item())

cache_first = attn_one(Q[t], K, V, t, blocked(T, 16))
print("cache-first aligned blocks:", torch.equal(cache_first, canonical))
```

Output:

```text
prefill vs decode block size: False
max abs difference: 7.450580596923828e-08
cache restart at token 74: False
max abs difference: 7.450580596923828e-09
cache-first aligned blocks: True
```

The first difference is roughly one ULP of an attention output in this setup, and most of the sixteen components differ by an ULP or so. That is enough to matter: the next projection amplifies the difference, and near a decision boundary it can change the argmax.

The second comparison isolates the cache-boundary problem. With a restarted block table, the query at position 83 reduces keys 0–73 in five blocks and keys 74–83 in a sixth. The canonical path reduces keys in blocks `[0, 16), [16, 32), …, [64, 80), [80, 96)`, masking the last two at position 83. Both compute the same softmax, but they group the additions differently. Updating the KV cache and page table before attention writes the suffix into the existing absolute block grid, so the kernel uses the aligned block table and returns the canonical bits. The final `True` is true by construction; the fix is to make that aligned block table the only one attention sees.

Real attention kernels parallelize the query dimension too, so each query is not computed independently in a Python loop. The invariant is the same: the arithmetic assigned to a query must depend on the query, its prefix, and fixed tile or block geometry—not on which other queries share the launch or where a cache happened to end. Cache-first updates, masked fixed-size blocks, and a fixed merge order provide that property. A GPU kernel must preserve the same arithmetic inside its query tiles; the serial loop here only isolates which additions are being compared.

> [!NOTE]
> A cache is allowed to remember a result. It is not allowed to change the order used to compute a result. If a prefix-cache hit returns a different value from recomputing the same prefix, the cache has become a hidden numerical input.

## Root cause 4: randomness and ties have hidden state

Even a perfectly deterministic forward pass needs a careful sampler. Greedy decoding has no random draws, but top-k, top-p, and temperature sampling do. A generator with mutable state is a shared resource: request A's draw depends on how many requests drew before it. Change the batch, reorder the queue, or preempt a request, and the same prompt with the same seed receives a different sequence of uniforms.

For request-level determinism, the random draws used at token position $i$ must be a function of the request's sampling key and $i$, not of the engine's RNG position. A per-call seeded generator demonstrates the principle.

```python
import torch

torch.manual_seed(0)
alone = torch.rand(1)

torch.manual_seed(0)
_, with_neighbor = torch.rand(2)
print("global RNG, alone:", alone.item())
print("global RNG, batched:", with_neighbor.item())

def uniform(request_seed, position):
    g = torch.Generator().manual_seed(request_seed * 1_000_003 + position)
    return torch.rand((), generator=g).item()

a = uniform(7, 0)
_ = uniform(9, 0)  # another request consumes randomness
b = uniform(7, 0)
print("keyed draws:", a, b, a == b)
```

Output:

```text
global RNG, alone: 0.49625658988952637
global RNG, batched: 0.7682217955589294
keyed draws: 0.4550679326057434 0.4550679326057434 True
```

The toy is a demonstration of keying, not a recipe for a production sampler. Seeding a fresh generator for every token is expensive, and `seed * 1_000_003 + position` is a weak key derivation. A real system should use a counter-based generator such as Philox and derive its counter from the request key, the token position, and a draw index. The draw index matters for samplers that consume a variable number of random values, such as rejection sampling, speculative decoding, or some multinomial implementations. If the number of draws depends on how many candidates were proposed, the next token's random stream changes unless the logical counter is keyed by `(request_key, position, draw_index)` rather than by call order.

The keyed version still needs a canonical probability path. If top-p sampling forms a cumulative distribution, the summation order over vocabulary entries must be fixed, and the slot where a threshold is crossed must be resolved consistently. Top-k and top-p also require sorting. Sorting probabilities with ties and a non-stable algorithm can assign the cutoff to different token IDs in different implementations. Break ties by token ID, and do the same for greedy argmax when two logits are exactly equal. These rules turn a sampler into a deterministic function of `(prompt, weights, sampling key)` even though its output is intentionally random across keys.

## Root cause 5: the trainer and sampler are different programs

Everything above can be solved separately in a trainer and an inference engine, and their outputs can still disagree. The sampler is built for latency at small batches and often uses paged KV caches, fused decoding kernels, speculative decoding, quantized weights, or a different parallelism strategy. The trainer is built for throughput at large token counts and long sequences, with its own fused operations, sharding, activation checkpointing, and accumulation rules. The same model definition becomes two different arithmetic programs.

With $p$ the trainer's distribution and $q$ the sampler's, their mismatch is $D_{\mathrm{KL}}(p \,\|\, q)$ above. If the two logit vectors differ only in their last bits, the KL is tiny but nonzero. The problem is not the magnitude of one token's KL. It is what happens when the mismatch is systematic and enters a training loop. Policy-gradient methods use the ratio

$$
\frac{\pi_{\text{trainer}}(y \mid x)}{\pi_{\text{sampler}}(y \mid x)}
= \exp\!\left(\log \pi_{\text{trainer}} - \log \pi_{\text{sampler}}\right),
$$

and a small log-probability error becomes a multiplicative bias in every importance weight. The same mismatch can change which token is greedy at a near-tie. Thinking Machines reported that removing the mismatch in their RL setup kept measured KL at zero; without correction, their earlier runs needed importance weighting to avoid a reward collapse. [Tinker's later report](https://thinkingmachines.ai/news/zero-train-inference-mismatch/) says KL0 is enabled for most of its served models, at no extra cost and with negligible throughput impact where it is enabled.

A mismatch can enter at several distinct layers:

- **Arithmetic order.** Different GEMM tile sizes, split-K choices, attention kernels, sequence sharding, or batch shapes change the order of a reduction even when the formula is unchanged.
- **Precision boundaries.** One stack keeps an LM-head output in FP32, while the other rounds it through BF16 before upcasting. One accumulates a reduction in FP32, while the other accumulates in a lower precision. One stores a checkpoint tensor in BF16 that was meant to be FP32.
- **Operation semantics.** Attention scaling, RoPE positions, causal masks, and sliding-window limits must mean the same thing. Tinker reports finding a sliding-window argument that was off by one: a model's window of $W$ tokens includes the current token, but FlashAttention's `window_size` argument counts tokens to the left, excluding the current one, so the kernel needed $W-1$. The report says variants of the bug appeared in several open-source libraries. The kernel was deterministic and the model was wrong.
- **Adapters and weight loading.** Merging a LoRA adapter into every weight before inference, merging it in a different precision, or forgetting to merge one projection changes the function being evaluated. The tokenizer and chat template are part of this interface too.
- **Concurrency and defects.** A scheduler that overlaps batch preparation with the current step can race on KV or prefix caches and corrupt state. That is not floating-point rounding at all. It is a correctness bug that appears as an occasional numerical mismatch.

Tinker's KL0 work is useful precisely because it turns all of these into one immediately visible signal. The report describes scheduler race conditions that corrupted KV caches, incorrect sliding-window handling, an extra BF16 truncation at the LM head, and a checkpoint with a parameter subset stored in the wrong precision. A tolerance-based comparison missed some of these; bitwise agreement did not. The lesson is that KL0 is a powerful divergence detector between the sampler's path and the trainer's path, not a correctness oracle. If both stacks share the same wrong mask or checkpoint bug, they can agree bitwise while both are wrong. Correctness still needs independent semantic tests and a high-precision reference.

### A toy cross-stack mismatch

The following program takes the same float32 hidden state and LM-head weights and evaluates two paths. The first keeps the FP32 logits. The second rounds the logits through BF16 and casts them back, representing an extra precision boundary in the sampler. It measures the bitwise agreement of log-probabilities, the mean per-token KL computed in float64, and a hand-built near-tie.

```python
import torch
import torch.nn.functional as F

torch.manual_seed(0)
h = torch.randn(8, 64, dtype=torch.float32)
w = torch.randn(128, 64, dtype=torch.float32)

trainer_logits = h @ w.T
sampler_logits = trainer_logits.bfloat16().float()

trainer_logp = F.log_softmax(trainer_logits, dim=-1)
sampler_logp = F.log_softmax(sampler_logits, dim=-1)

same_bits = torch.equal(trainer_logp.view(torch.int32), sampler_logp.view(torch.int32))
p64 = F.log_softmax(trainer_logits.double(), dim=-1)
q64 = F.log_softmax(sampler_logits.double(), dim=-1)
kl = (p64.exp() * (p64 - q64)).sum(dim=-1)
print("identical log-probability bits:", same_bits)
print("logit max abs difference:", (trainer_logits - sampler_logits).abs().max().item())
print("KL mean / max:", kl.mean().item(), kl.max().item())

close = torch.tensor([2.0, 2.0078125, 0.5, -1.0], dtype=torch.float32)
rounded = close.bfloat16().float()
print("argmax fp32 / bf16:", close.argmax().item(), rounded.argmax().item(), rounded.tolist())
```

Output:

```text
identical log-probability bits: False
logit max abs difference: 0.06077384948730469
KL mean / max: 0.0001663330751701639 0.0002999793540729675
argmax fp32 / bf16: 1 0 [2.0, 2.0, 0.5, -1.0]
```

The mean KL is on the order of $10^{-4}$, which an aggregate dashboard could easily mistake for noise. The raw-bit check has no such ambiguity. The near-tie shows why a small arithmetic difference can become a discrete one. Around 2, BF16 spacing is $1/64 = 0.015625$. The value $2.0078125$ is exactly half a step above 2 and rounds to 2 under ties-to-even, leaving logits 0 and 1 equal. The FP32 path picks token 1; the BF16 path takes the first token of the tie.

The operational KL0 gate should therefore be a bitwise comparison of log-probabilities, not a computed KL below a threshold. A KL number is still useful telemetry: it shows which tokens and rows are drifting and how large the effect is. But a thresholded aggregate can average away a per-token mismatch, and a match within a tolerance does not establish that the two computations were identical. If the encoded log-probability bits are equal, the distributions they represent are identical and the true KL is zero.

### What Tinker's KL0 result does and does not claim

The [Tinker report](https://thinkingmachines.ai/news/zero-train-inference-mismatch/) is important as an existence proof. It reports bitwise-identical log-probabilities for every token between trainer and sampler for most of its served models, with KL0 enabled by default for a long list of them at no additional cost and with negligible throughput impact where it is enabled. That means the training and inference teams did not merely reduce the average gap; they eliminated it on the supported path.

The scope matters. KL0 is reported for the same weights and inputs under a matched numerical configuration on that path. It does not remove sampling randomness: the sampler and trainer can still draw different completions, and asynchronous RL still has nonzero KL because the sampler is behind the trainer, which is policy lag rather than a numerical defect. Service restarts can temporarily put the two sides on different policies. Some architectures remain on the older path because matching them efficiently is harder; the report cites MLA and sliding-window-attention bounded replay as examples, while noting that KL0 is often still implemented internally for correctness. Those architectures show that the invariant is not free everywhere; it is a deliberate engineering choice about where to pay for it.

## Making every source an invariant

The fixes are easier to remember as one rule: **every arithmetic and sampling choice must be a function of declared inputs, never of the execution schedule.** The table below is the checklist I would use for an engine or a training–inference pair.

| Source of variation            | Hidden input that changes the result                          | Invariant to enforce                                      | Main mechanism                                                                                       | Test                                                                                                           |
| ------------------------------ | ------------------------------------------------------------- | --------------------------------------------------------- | ---------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------- |
| Rounding and non-associativity | The chosen summation order                                    | One specified order for each logical reduction            | Explicit block/tree reduction policy                                                                 | Check the operator spec; compare with a float64 reference for accuracy (determinism is tested in the next row) |
| Kernel dispatch                | Batch shape, tile shape, split count, atomics, device count   | Reduction tree depends only on the reduction domain       | Batch-invariant kernels; fixed split size; deterministic split-K combine; deterministic collectives  | Vary batch size, batch position, padding, and topology; require raw-bit equality                               |
| Batching and KV scheduling     | Co-batched tokens, padding, chunking, cache hits, preemption  | Result for a token depends only on its prefix and weights | Masked fixed slots; fixed-size KV blocks; fixed merge order; update cache before attention           | Compare prefill, chunked prefill, decode, cache hit, and recomputation bitwise                                 |
| Sampler state and ties         | Global RNG position, sort order, tie resolution               | Randomness depends only on request key and token position | Stateless or counter-based RNG; stable token-ID tie-breaks; canonical probability summation          | Replay the same request under different neighbors and preemption; compare token IDs                            |
| Trainer–sampler divergence     | Precision boundaries, fused operations, model semantics, bugs | Same arithmetic on the declared domain                    | Shared or matched kernels; explicit precision map; adapter and checkpoint checks; model-level tests  | Compare per-token log-probability bits during prefill and decode; monitor KL separately                        |
| Platform and library drift     | Hardware ISA, compiler contractions, transcendental routines  | Same canonical arithmetic on every platform in scope      | Pin the stack, or implement canonical arithmetic for the operations that must match across platforms | Cross-platform bitwise suite if this is part of the contract                                                   |

Several details make the checklist practical.

**Write down the scope and the manifest.** Record the weights hash, tokenizer, adapter state, precision policy, library and driver versions, kernel configuration, and parallelism. “Deterministic” without this record is not a testable claim. If cross-platform identity is required, say so early; it changes which kernels are allowed.

**Give every reduction an owner.** RMSNorm, softmax, GEMM, attention, the sampler's cumulative sums, and every collective need a defined order. Batch-invariant kernels can often be built by fixing tile shapes and reduction geometry even when the batch is small, at some cost in utilization. Where a fast path cannot prove the invariant, keep a slower canonical path.

**Make request state and sampling explicit.** Mask padded positions with explicit position IDs, align KV blocks to absolute sequence positions, and make prefix-cache hits return the same bits as recomputation. Key random draws by request, token position, and draw index; resolve ties by token ID, and use canonical summation and threshold rules for top-k, top-p, and inverse CDF. A cache and a generator should save work or supply randomness, not redefine the arithmetic.

**Match meaning before matching bits.** A trainer and sampler that both use the same BF16 LM head but disagree about a sliding-window boundary will not be fixed by a better GEMM. Test model semantics independently: compare logits and hidden states against a simple high-precision reference on tiny inputs, and check masks, positions, and adapters directly.

**Gate on bits and diagnose with numbers.** Use `torch.equal` on raw integer views or a hash of the bit pattern for the pass/fail gate. Use maximum ULP distance, maximum absolute error, and KL as diagnostics. Test the full forward path and the log-softmax path, not only the final argmax.

**Test schedules, not just seeds.** Run the same requests with different batch neighbors, batch sizes, paddings, chunk boundaries, prefix-cache hit patterns, preemption, and supported topologies. A useful shape fuzz includes sequence lengths on both sides of every block boundary. For RL, compare sampler and trainer log-probabilities token by token, during prefill and every decode step, and include adapter and checkpoint-loading tests.

**Keep correctness tests separate.** Bitwise agreement cannot catch a bug shared by both stacks, so compare selected small cases against a float64 implementation or a simple reference transformer. Check that the fast kernels, fused operations, and sharded model agree with the unsharded model within an accuracy budget. KL0 is a divergence detector, not a correctness proof.

**Remember backward and the optimizer.** KL0 constrains the forward distribution. Fully deterministic training also needs deterministic backward kernels, gradient accumulation, all-reduce order, and optimizer updates. FlashAttention backward, scatter-adds, routing, and gradient reductions are places where atomics or dynamic scheduling may reappear even when the forward pass is clean.

Performance is the constraint on this whole program, not an afterthought. Fixing a kernel configuration can waste tensor-core work at small batch sizes; fixed-size KV splits can leave latency on the table during decode; avoiding atomics can add a reduction step. The original unoptimized deterministic vLLM experiment in the Thinking Machines post took 55 seconds for a workload that took 26 seconds with the default configuration, and improved to 42 seconds with a better attention kernel. Tinker reports that the cost is negligible for most supported models, while the excluded MLA and sliding-window cases show where it is not free. The pattern is to optimize inside the invariance class—better fixed tiles, persistent kernels, faster canonical combines—rather than letting the scheduler choose a different arithmetic program under load.

## What full determinism does not mean

Cross-platform bitwise identity is a different and much more expensive promise. Hardware FMA behavior, compiler contraction, reciprocal and rsqrt approximations, and tensor-core accumulation can differ across generations and vendors even when the high-level reduction order is fixed. Pinning the hardware and software stack gives a broad and useful determinism contract. Matching across platforms requires canonical arithmetic for the sensitive operations, such as software implementations of the relevant floating-point routines or fixed-point representations, and the performance cost can be large. It should be an explicit product requirement rather than an assumed property of “deterministic algorithms.”

Nor does determinism mean that sampling becomes predictable. A deterministic sampler is a pure function of the prompt, weights, sampling parameters, and key. The same key returns the same output under any schedule; different keys still produce different samples. That separation is what makes the random part debuggable without making the model's math unpredictable.

The final point is the one worth keeping. A temperature-zero LLM request is not failing to be deterministic because floating point is inherently random. It is deterministic already for a fixed kernel, fixed shape, and fixed input. It becomes nondeterministic when hidden inputs such as batch size, co-batched requests, sequence chunking, KV-cache state, device topology, RNG position, or the choice of trainer versus sampler enter the arithmetic. Each of those is a design decision. Making it explicit and invariant is how a serving stack moves from “same input usually gives the same answer” to bitwise reproducibility—and how a training stack gets a reliable zero to test against.
