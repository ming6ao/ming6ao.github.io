---
title: "Bitwise Determinism in LLM Inference: From Non-Associativity to KL0"
pubDatetime: 2026-12-30T16:05:00-08:00
status: published
tags:
  - numerics
  - determinism
  - inference
  - training
  - rl
description: "The technical companion to Why the Same Prompt Can Give Different Answers: determinism contracts, kernel and attention reduction order, sampler state, KL0, and the tests that enforce them."
---

This is the technical companion to [Why the Same Prompt Can Give Different Answers](/posts/bitwise-determinism-llm-inference/). The main post gives the intuition and the four rules. This companion records the formal contracts, derivations, implementation details, evidence, and limits behind them.

Every runnable experiment is in the [CPU-only notebook](https://colab.research.google.com/github/ming6ao/ming6ao.github.io/blob/main/notebooks/bitwise-determinism-llm-inference.ipynb). The experiments isolate arithmetic mechanisms; they are not models of a particular cuBLAS or FlashAttention kernel, and exact bit patterns can vary across PyTorch and CPU builds.

## What must stay bitwise identical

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

In this companion, **full determinism** means request determinism plus matched-environment KL0; cross-platform bitwise identity is a stronger contract, discussed at the end.

For KL0, let $p = \pi_{\mathrm{trainer}}(\cdot \mid x)$ and $q = \pi_{\mathrm{sampler}}(\cdot \mid x)$ be the two next-token distributions. Their divergence is

$$
D_{\mathrm{KL}}(p \,\|\, q) = \sum_v p(v)\,\log\frac{p(v)}{q(v)}.
$$

[Zero train-inference mismatch](https://thinkingmachines.ai/news/zero-train-inference-mismatch/) means $p = q$ for the same weights and input tokens under a matched numerical configuration, enforced by bitwise-identical log-probabilities so the true divergence is exactly zero.

> [!IMPORTANT]
> A bitwise comparison answers “did these executions run the same numerical program?” It does not answer “is that program correct?” A shared bug or a wrong model equation can be perfectly deterministic. Determinism tests and accuracy tests are both necessary.

## Non-associativity and the need for an explicit order

Floating-point numbers have a fixed number of significant bits. Adding a small number to a large one shifts the small number's bits to the right, and some fall off. The rounding error depends on the size of the running total, so it depends on the order of additions.

In float32, the spacing between representable numbers at $2^{24} = 16{,}777{,}216$ is 2. The value $1$ is half a unit in the last place (ULP), exactly halfway between two representable neighbors, and ties round to the even significand. Adding 1 to $2^{24}$ therefore rounds back to $2^{24}$.

Grouping $(2^{24} + 1) - 2^{24}$ adds the first two terms and loses the 1. Grouping $2^{24} + (1 - 2^{24})$ first forms $-16{,}777{,}215$, whose magnitude is below $2^{24}$; that value is exactly representable, and adding it to $2^{24}$ gives exactly 1. Both are valid float32 evaluations. The exact sum is 1, but “the exact sum” is not what the hardware returns. The hardware returns the result of a particular sequence of roundings. Notebook §1 reproduces both groupings and lets you change the terms.

This is why a neural network's mathematical specification is not a numerical specification. Matrix multiplication, layer normalization, softmax, and attention all contain reductions, and every reduction needs a summation policy. The policy might be left-to-right, pairwise, blocked, or a hardware-specific tensor-core tree. Two policies generally produce different bits, and they can legitimately differ in accuracy as well.

A float64 reference is useful here, but for a different purpose. It tells us how far an answer is from a more accurate one. It does not nominate a winner between two float32 orders. A deterministic system can use a less accurate order as long as it uses that order everywhere. More precision narrows the differences between orders but does not remove the need to specify one; a deterministic float32 kernel is preferable to a non-deterministic float64 kernel when the contract is bitwise reproducibility.

Non-associativity is a precondition, not nondeterminism by itself. A fixed-shape kernel that always adds in the same order is deterministic even though another order would produce different bits. The problem begins when the execution schedule chooses the order.

## Kernel-level reduction order

If the order were written in the model definition, the problem would end here. It is not. The order is chosen at runtime by kernels and libraries, often to fill the available hardware.

A matrix multiplication partitions its output into tiles. Each tile may keep the entire reduction over $K$ inside one compute unit, or split $K$ across units and combine partial results. Split-K is attractive when the output is small and the machine needs more parallelism, which is exactly the low-batch inference regime. The number and size of splits can change with the number of rows $M$, and the combine step adds the partials in another order. Stream-K goes further: it divides the reduction differently for different output tiles, so the numerics can depend on an element's position in the batch, not just on the batch size.

> [!DEFINITION] Split-K and Stream-K
> Split-K splits the reduction dimension $K$ across compute units and combines partial sums. Stream-K assigns reduction work across tiles, so different tiles can use different splits.

Normalization has the same behavior in miniature. With many rows, the natural strategy is to assign one row to a core and reduce that row entirely within the core. Add or remove rows and the core assignment changes, but each row's order can remain the same. Drop to a small batch, though, and the kernel may split one row across several cores to use the machine. Now the row's reduction tree has changed because unrelated requests were absent. Notebook §2 models this scheduling decision on a 512-element float32 row.

Some kernels use atomic additions or dynamic work queues, which can change the result from one run to the next. These are real sources of nondeterminism, particularly in backward passes, scatter operations, and expert dispatch. They are not the main explanation for the ordinary forward pass: the forward pass of a transformer mostly has enough batch or output parallelism to avoid atomics, and its kernels are typically repeatable for fixed shapes. The more common failure is not run-to-run randomness but shape-dependent determinism.

The same issue appears across devices. Tensor parallelism changes GEMM shapes and adds partial-sum reductions. Context parallelism splits attention across a sequence and combines partial softmax states; the combine order depends on the number of shards. Expert parallelism adds an all-to-all and a weighted combine whose order depends on routing and placement. A kernel can be perfectly deterministic within each configuration and still produce different bits when the configuration changes.

> [!DEFINITION] GEMM and parallelism
> A GEMM is a general matrix multiply. Tensor parallelism splits layer matrices across devices. Context parallelism splits a sequence across devices. Expert parallelism routes tokens to different expert weights across devices. A collective operation combines data across devices, and an all-reduce sums values across devices.

The idea behind [batch-invariant kernels](https://github.com/thinking-machines-lab/batch_invariant_ops) is to use a fixed arithmetic schedule for a given reduction domain. For a fixed-length reduction, that can mean a fixed tree or a fixed block decomposition with a fixed combine order. When the reduction domain itself can grow, as it does for attention, the policy needs a fixed block width so the per-block arithmetic stays fixed.

Moving from batch invariance to topology invariance requires the same discipline for collectives and attention combines. A fixed logical reduction tree has to survive being cut across devices, or the partial results have to be gathered and combined in a canonical order. A deterministic collective algorithm is part of the numerical contract.

> [!TIP]
> The invariant is not “always use eight splits.” It is “the reduction tree for a logical element is a function only of that element's reduction domain.” Batch size, batch position, and unrelated requests are not part of that domain.

## Sequence scheduling and attention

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

> [!DEFINITION] Attention kernels
> Online softmax computes softmax in blocks without storing all scores. FlashAttention is an attention kernel that uses online softmax. FlashDecoding splits the KV cache across compute units.

In the [Thinking Machines experiments](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/), the fix had two parts. First, update the KV cache and page table before attention so that keys and values are laid out consistently regardless of how many tokens are new. Second, use fixed-size KV splits so that a query's reduction order does not depend on how much of the sequence has already been processed. The complete policy also fixes the tile shapes in the attention kernel.

Notebook §3 models two schedule changes on one query in a 96-token sequence: 32-token prefill blocks versus 16-token decode blocks, and a 74-token cached prefix whose suffix is blocked from its own start rather than from absolute position 74. The first difference is roughly one ULP of an attention output in that setup. The second comparison isolates the cache-boundary problem. With a restarted block table, the query at position 83 reduces keys 0–73 in five blocks and keys 74–83 in a sixth. The canonical path reduces keys in blocks $[0, 16), [16, 32), \ldots, [64, 80), [80, 96)$, masking the last two at position 83. Both compute the same softmax, but they group the additions differently. Updating the KV cache and page table before attention writes the suffix into the existing absolute block grid, so the kernel uses the aligned block table and returns the canonical bits.

Real attention kernels parallelize the query dimension, so the notebook's serial loop is not a model of the full kernel. The invariant is the same: the arithmetic must depend on the query, its prefix, and fixed block geometry, not on which queries share a launch or where a cache ended. A GPU kernel must preserve that arithmetic inside its query tiles.

> [!NOTE]
> A cache is allowed to remember a result. It is not allowed to change the order used to compute a result. If a prefix-cache hit returns a different value from recomputing the same prefix, the cache has become a hidden numerical input.

## Sampling: keys, draws, and ties

Even a perfectly deterministic forward pass needs a careful sampler. Greedy decoding has no random draws, but top-k, top-p, and temperature sampling do. A generator with mutable state is a shared resource: request A's draw depends on how many requests drew before it. Change the batch, reorder the queue, or preempt a request, and the same prompt with the same seed receives a different sequence of uniforms.

For request-level determinism, the random draws used at token position $i$ must be a function of the request's sampling key and $i$, not of the engine's RNG position. Notebook §4 demonstrates the principle with a per-call seeded generator.

> [!DEFINITION] Sampling terms
> A logit is an unnormalized score before softmax. Temperature scales logits before sampling. Top-k keeps the $k$ highest-scoring tokens. Top-p keeps the smallest set of tokens whose probability reaches $p$. RNG means random number generator. Philox is a counter-based generator.

The toy demonstrates keying; it is not a production sampler. Reseeding per token is expensive, and deriving a seed with `seed * 1_000_003 + position` is a weak key derivation. Use a counter-based generator such as Philox keyed by `(request_key, position, draw_index)`. The draw index matters when a sampler consumes a variable number of random values, as rejection sampling, some multinomial samplers, and speculative decoding do; otherwise the next token's stream depends on how many candidates were proposed.

The keyed version still needs a canonical probability path. If top-p sampling forms a cumulative distribution, the summation order over vocabulary entries must be fixed, and the slot where a threshold is crossed must be resolved consistently. Top-k and top-p also require sorting. Sorting probabilities with ties and a non-stable algorithm can assign the cutoff to different token IDs in different implementations. Break ties by token ID, and do the same for greedy argmax when two logits are exactly equal. These rules turn a sampler into a deterministic function of `(prompt, weights, sampling key)` even though its output is intentionally random across keys.

## Training and serving are different programs

Everything above can be solved separately in a trainer and an inference engine, and their outputs can still disagree. The sampler is built for latency at small batches and often uses paged KV caches, fused decoding kernels, speculative decoding, quantized weights, or a different parallelism strategy. The trainer is built for throughput at large token counts and long sequences, with its own fused operations, sharding, activation checkpointing, and accumulation rules. The same model definition becomes two different arithmetic programs.

With $p$ the trainer's distribution and $q$ the sampler's, their mismatch is $D_{\mathrm{KL}}(p \,\|\, q)$. For a sampled token $y$, the log-ratio used in an importance weight is $\log p(y \mid x) - \log q(y \mid x)$; the KL is its expectation over tokens drawn from $p$. If the two logit vectors differ only in their last bits, the KL is tiny but nonzero. The problem is not the magnitude of one token's KL. It is what happens when the mismatch is systematic and enters a training loop. Policy-gradient methods use the ratio

$$
\frac{\pi_{\text{trainer}}(y \mid x)}{\pi_{\text{sampler}}(y \mid x)}
= \exp\!\left(\log \pi_{\text{trainer}} - \log \pi_{\text{sampler}}\right),
$$

and a small log-probability error becomes a multiplicative bias in every importance weight. The same mismatch can change which token is greedy at a near-tie. Thinking Machines reported that removing the mismatch in their RL setup kept measured KL at zero; without correction, their earlier runs needed importance weighting to avoid a reward collapse.

A mismatch can enter at several distinct layers:

- **Arithmetic order.** Different GEMM tile sizes, split-K choices, attention kernels, sequence sharding, or batch shapes change the order of a reduction even when the formula is unchanged.
- **Precision boundaries.** One stack keeps an LM-head output in FP32, while the other rounds it through BF16 before upcasting. One accumulates a reduction in FP32, while the other accumulates in a lower precision. One stores a checkpoint tensor in BF16 that was meant to be FP32.
- **Operation semantics.** Attention scaling, rotary position embeddings (RoPE), causal masks, and sliding-window limits must mean the same thing. A deterministic kernel with the wrong boundary is still the wrong model.
- **Adapters and weight loading.** Merging a low-rank adaptation (LoRA) adapter into every weight before inference, merging it in a different precision, or forgetting to merge one projection changes the function being evaluated. The tokenizer and chat template are part of this interface too.
- **Concurrency and defects.** A scheduler that overlaps batch preparation with the current step can race on KV or prefix caches and corrupt state. That is not floating-point rounding at all. It is a correctness bug that appears as an occasional numerical mismatch.

> [!DEFINITION] Numeric formats and LM head
> FP32, BF16, and FP64 are 32-bit, 16-bit, and 64-bit floating-point formats. The LM head is the final layer that maps hidden states to vocabulary scores.

Notebook §5 compares the same FP32 logits kept in FP32 with logits rounded through BF16. The mean KL is on the order of $10^{-4}$, which an aggregate dashboard could easily mistake for noise. The raw-bit check has no such ambiguity. The near-tie shows why a small arithmetic difference can become a discrete one. Around 2, BF16 spacing is $1/64 = 0.015625$. The value $2.0078125$ is exactly half a step above 2 and rounds to 2 under ties-to-even, leaving logits 0 and 1 equal. The FP32 path picks token 1; the BF16 path takes the first token of the tie.

The operational KL0 gate should therefore be a bitwise comparison of log-probabilities, not a computed KL below a threshold. A KL number is still useful telemetry: it shows which tokens and rows are drifting and how large the effect is. But a thresholded aggregate can average away a per-token mismatch, and a match within a tolerance does not establish that the two computations were identical. If the encoded log-probability bits are equal, the distributions they represent are identical and the true KL is zero.

Tinker's KL0 work makes all of these failure modes visible through one signal. The [report](https://thinkingmachines.ai/news/zero-train-inference-mismatch/) describes scheduler races that corrupted KV caches, an extra BF16 truncation at the LM head, and a checkpoint with a parameter subset stored in the wrong precision. It also describes a sliding-window argument that was off by one: a model's window of $W$ tokens includes the current token, while FlashAttention's `window_size` counts tokens to the left, excluding it, so the kernel needed $W-1$. The report says variants appeared in several open-source libraries. A tolerance-based comparison missed some of these; bitwise agreement did not.

### What Tinker's KL0 result does and does not claim

The Tinker report is an existence proof. It reports bitwise-identical log-probabilities for every token between trainer and sampler for most of its served models, with KL0 enabled by default for a long list of them at no additional cost and with negligible throughput impact where it is enabled. The two teams did not merely reduce the average gap; they eliminated it on the supported path.

The scope matters. KL0 is reported for the same weights and inputs under a matched numerical configuration on that path. It does not remove sampling randomness: the sampler and trainer can still draw different completions, and asynchronous RL still has nonzero KL because the sampler is behind the trainer, which is policy lag rather than a numerical defect. Service restarts can temporarily put the two sides on different policies. Some architectures remain on the older path because matching them efficiently is harder; the report cites multi-head latent attention (MLA) and sliding-window-attention bounded replay as examples, while noting that KL0 is often still implemented internally for correctness. The invariant is not free everywhere; it is a deliberate engineering choice about where to pay for it.

## The full invariance and test matrix

The rule is **every arithmetic and sampling choice must be a function of declared inputs, never of the execution schedule.** This is the checklist for an engine or a training–inference pair.

| Source of variation            | Hidden input that changes the result                          | Invariant to enforce                                      | Main mechanism                                                                                       | Test                                                                                                           |
| ------------------------------ | ------------------------------------------------------------- | --------------------------------------------------------- | ---------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------- |
| Rounding and non-associativity | The chosen summation order                                    | One specified order for each logical reduction            | Explicit block/tree reduction policy                                                                 | Check the operator spec; compare with a float64 reference for accuracy (determinism is tested in the next row) |
| Kernel dispatch                | Batch shape, tile shape, split count, atomics, device count   | Reduction tree depends only on the reduction domain       | Batch-invariant kernels; fixed split size; deterministic split-K combine; deterministic collectives  | Vary batch size, batch position, padding, and topology; require raw-bit equality                               |
| Batching and KV scheduling     | Co-batched tokens, padding, chunking, cache hits, preemption  | Result for a token depends only on its prefix and weights | Masked fixed slots; fixed-size KV blocks; fixed merge order; update cache before attention           | Compare prefill, chunked prefill, decode, cache hit, and recomputation bitwise                                 |
| Sampler state and ties         | Global RNG position, sort order, tie resolution               | Randomness depends only on request key and token position | Stateless or counter-based RNG; stable token-ID tie-breaks; canonical probability summation          | Replay the same request under different neighbors and preemption; compare token IDs                            |
| Trainer–sampler divergence     | Precision boundaries, fused operations, model semantics, bugs | Same arithmetic on the declared domain                    | Shared or matched kernels; explicit precision map; adapter and checkpoint checks; model-level tests  | Compare per-token log-probability bits during prefill and decode; monitor KL separately                        |
| Platform and library drift     | Hardware ISA, compiler contractions, transcendental routines  | Same canonical arithmetic on every platform in scope      | Pin the stack, or implement canonical arithmetic for the operations that must match across platforms | Cross-platform bitwise suite if this is part of the contract                                                   |

Four points are easy to miss in practice.

**Pin the contract and the stack.** Record the weights hash, tokenizer, adapter state, precision policy, library and driver versions, kernel configuration, and parallelism. “Deterministic” without that record is not testable. If cross-platform identity is required, say so early; it changes which kernels are allowed.

**Gate on bits, and test schedules rather than seeds.** Use raw-bit equality or a hash of the bit pattern as the pass/fail gate, with ULP distance, absolute error, and KL as diagnostics. Compare the full forward and log-softmax paths, not just the final argmax. Run the same requests with different batch neighbors, sizes, paddings, chunk boundaries, prefix-cache hit patterns, preemption, and supported topologies, including sequence lengths on both sides of every block boundary. For RL, compare sampler and trainer log-probabilities token by token during prefill and every decode step, and include adapter and checkpoint-loading tests.

**Test correctness separately.** KL0 shows that two paths agree, not that either is right. Check masks, positions, adapters, and model equations against a small float64 reference transformer, and check that fast, fused, and sharded paths agree with their unsharded counterparts within an accuracy budget.

**Remember backward and the optimizer.** KL0 constrains the forward distribution. Deterministic training also needs deterministic backward kernels, gradient accumulation, all-reduce order, and optimizer updates. FlashAttention backward, scatter-adds, routing, and gradient reductions are places where atomics or dynamic scheduling may reappear even when the forward pass is clean.

Performance is the constraint on this whole program, not an afterthought. Fixing a kernel configuration can waste tensor-core work at small batch sizes; fixed-size KV splits can leave latency on the table during decode; avoiding atomics can add a reduction step. The original unoptimized deterministic vLLM experiment in the Thinking Machines post took 55 seconds for a workload that took 26 seconds with the default configuration, and improved to 42 seconds with a better attention kernel. Tinker reports that the cost is negligible for most supported models, while the excluded MLA and sliding-window cases show where it is not free. Where a fast path cannot prove the invariant, keep a slower canonical path. The pattern is to optimize inside the invariance class—better fixed tiles, persistent kernels, faster canonical combines—rather than letting the scheduler choose a different arithmetic program under load.

## Limits: platforms, sampling, and gradients

Cross-platform bitwise identity is a different and much more expensive promise. Hardware fused multiply-add (FMA) behavior, compiler contraction, reciprocal and rsqrt approximations, and tensor-core accumulation can differ across generations and vendors even when the high-level reduction order is fixed. Pinning the hardware and software stack gives a broad and useful determinism contract. Matching across platforms requires canonical arithmetic for the sensitive operations, such as software implementations of the relevant floating-point routines or fixed-point representations, and the performance cost can be large. It should be an explicit product requirement rather than an assumed property of “deterministic algorithms.”

Nor does determinism mean that sampling becomes predictable. A deterministic sampler is a pure function of the prompt, weights, sampling parameters, and key. The same key returns the same output under any schedule; different keys still produce different samples. That separation is what makes the random part debuggable without making the model's math unpredictable.

Finally, KL0 is a forward-pass contract. Gradients, optimizer state, and data ordering have their own sources of nondeterminism, and backward kernels that use atomics or dynamic work assignment need their own invariants. A system can have perfect forward agreement and still produce a different training trajectory after one backward step.
