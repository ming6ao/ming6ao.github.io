---
title: "Why the Same Prompt Can Give Different Answers"
pubDatetime: 2026-12-15T15:20:00-08:00
modDatetime: 2026-12-30T16:00:00-08:00
status: published
tags:
  - numerics
  - determinism
  - inference
  - training
  - rl
description: "A plain-language guide to bitwise determinism in LLM inference: why temperature zero is not enough, and how batching, caching, sampling, and the training-serving gap change the result."
---

Ask a language model the same question twice with temperature set to zero—the setting that always picks the highest-scoring next token—and you may get two answers. That is surprising because this greedy decoding makes no random choices. [Thinking Machines Lab](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/) found that 1,000 greedy completions from one model produced 80 distinct outputs. The outputs agreed for 102 tokens, then diverged: 992 completions said “Queens, New York” and 8 said “New York City.” After replacing the relevant inference kernels with batch-invariant versions, all 1,000 completions were identical.

The usual explanation is that GPUs are parallel, parallel additions happen in an unpredictable order, and floating-point addition is not associative: grouping the same additions differently can change the result. Every clause is true, but the conclusion is misleading. Run the same matrix multiplication on the same tensors with the same shape a thousand times and you will usually get the same bits a thousand times. Whatever makes the _server_ nondeterministic has to vary between requests, even when the prompt does not.

**The short version:** floating-point arithmetic has no canonical order. An LLM engine chooses the order at runtime, and choices such as batch neighbors, cache boundaries, and device splits can change the last bits of a calculation. The fix is to make those choices depend only on the request, not on how the server happened to schedule it.

<figure class="bd-figure">
  <div class="bd-canvas">
    <div class="bd-pipeline">
      <div>
        <span class="bd-label">Fixed by you</span>
        <div class="bd-pill-row">
          <span class="bd-pill">Prompt</span>
          <span class="bd-pill">Weights</span>
          <span class="bd-pill">Sampling settings</span>
        </div>
      </div>
      <span class="bd-arrow" aria-hidden="true">→</span>
      <div class="bd-node bd-node-engine">Engine runs the model<small>Which arithmetic program?</small></div>
      <span class="bd-arrow" aria-hidden="true">→</span>
      <div>
        <span class="bd-label">Observed</span>
        <div class="bd-pill-row">
          <span class="bd-pill">Token IDs</span>
        </div>
      </div>
      <div class="bd-feedback">
        <span class="bd-feedback-label">▲ chosen at runtime</span>
        <div class="bd-schedule"><strong>Hidden schedule inputs</strong> · batch neighbors · padding · chunking · cache layout · device splits · RNG position</div>
      </div>
    </div>
  </div>
  <figcaption>The same prompt and weights still pass through choices the user never specified. Those choices can select a different arithmetic order and change the last bits.</figcaption>
</figure>

Every experiment mentioned here is in a CPU-only companion notebook:

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ming6ao/ming6ao.github.io/blob/main/notebooks/bitwise-determinism-llm-inference.ipynb)

The notebook contains the runnable examples and their outputs. This guide stays code-free. For derivations, edge cases, and the research evidence, see the [technical companion](/posts/bitwise-determinism-llm-inference-deep-dive/).

## A fixed program can still produce different bits

A result is always deterministic relative to some list of inputs. For an LLM, we want something stronger than “the same program usually returns the same thing.” Call a service **request-deterministic** when the same prompt, weights, and sampling settings produce the same token IDs in the same positions every time.

What has to stay fixed for that to hold? Not just the prompt. The engine also makes a series of runtime choices: which requests share a batch, how much padding a batch carries, how a long prompt is split, where a cached prefix ends, which kernel runs, how a sum is divided across compute units, and how work is spread across devices. Call these choices the **schedule**. The user controls the prompt and weights. The user does not control the schedule. Making the schedule disappear from the output is the engineering problem.

Floating-point arithmetic is where the schedule gets a chance to matter. A float32 number has a fixed number of significant bits. At $2^{24} = 16{,}777{,}216$, the spacing between representable float32 numbers is 2. The value 1 is exactly halfway between two neighbors, and ties round to the even neighbor. Adding 1 to $2^{24}$ therefore rounds back to $2^{24}$.

Now add three numbers in two different groupings:

<figure class="bd-figure">
  <div class="bd-canvas">
    <div class="bd-pair">
      <div class="bd-pair-card bd-pair-card-a">
        <span class="bd-label">Grouping A</span>
        <div class="bd-expression">(2<sup>24</sup> + 1) − 2<sup>24</sup></div>
        <div class="bd-steps">
          <span class="bd-step">2<sup>24</sup> + 1 → 2<sup>24</sup></span>
          <span class="bd-step">2<sup>24</sup> − 2<sup>24</sup></span>
        </div>
        <div class="bd-result">0</div>
      </div>
      <div class="bd-pair-card bd-pair-card-b">
        <span class="bd-label">Grouping B</span>
        <div class="bd-expression">2<sup>24</sup> + (1 − 2<sup>24</sup>)</div>
        <div class="bd-steps">
          <span class="bd-step">1 − 2<sup>24</sup> → −16,777,215</span>
          <span class="bd-step">2<sup>24</sup> + (−16,777,215)</span>
        </div>
        <div class="bd-result bd-result-warm">1</div>
      </div>
    </div>
  </div>
  <figcaption>Both are valid float32 evaluations of the same three values. Grouping A loses the 1 when 2<sup>24</sup> + 1 is rounded; grouping B never forms that intermediate value. The exact sum is 1, but hardware returns the result of a particular sequence of roundings.</figcaption>
</figure>

A neural network performs reductions everywhere: matrix multiplications, normalization, softmax, and attention all combine many values into one. A **reduction** is any operation that collapses many values into a single result, such as a sum or a maximum. Each reduction needs an order. Two orders can produce different low bits even when both are accurate enough.

Non-associativity is a precondition for this behavior, not nondeterminism by itself. A fixed kernel that always adds in the same order is deterministic, even though a different order would produce different bits. The trouble starts when the schedule chooses the order.

<figure class="bd-figure">
  <div class="bd-canvas">
    <div class="bd-batch">
      <div class="bd-batch-row">
        <div class="bd-batch-head">
          <span class="bd-label">Batch of 1</span>
          <span class="bd-small">2 partial sums, then one combine</span>
        </div>
        <div class="bd-blocks" role="img" aria-label="A row of 512 values split into two equal groups of 256.">
          <span class="bd-block bd-block-a" aria-hidden="true"></span>
          <span class="bd-block bd-block-a" aria-hidden="true"></span>
          <span class="bd-block bd-block-a" aria-hidden="true"></span>
          <span class="bd-block bd-block-a" aria-hidden="true"></span>
          <span class="bd-block bd-block-a" aria-hidden="true"></span>
          <span class="bd-block bd-block-a" aria-hidden="true"></span>
          <span class="bd-block bd-block-a" aria-hidden="true"></span>
          <span class="bd-block bd-block-a" aria-hidden="true"></span>
          <span class="bd-block bd-block-b" aria-hidden="true"></span>
          <span class="bd-block bd-block-b" aria-hidden="true"></span>
          <span class="bd-block bd-block-b" aria-hidden="true"></span>
          <span class="bd-block bd-block-b" aria-hidden="true"></span>
          <span class="bd-block bd-block-b" aria-hidden="true"></span>
          <span class="bd-block bd-block-b" aria-hidden="true"></span>
          <span class="bd-block bd-block-b" aria-hidden="true"></span>
          <span class="bd-block bd-block-b" aria-hidden="true"></span>
        </div>
      </div>
      <div class="bd-batch-row">
        <div class="bd-batch-head">
          <span class="bd-label">Batch of 4</span>
          <span class="bd-small">8 partial sums, then one combine</span>
        </div>
        <div class="bd-blocks" role="img" aria-label="The same row split into eight equal groups of 64.">
          <span class="bd-block bd-block-a" aria-hidden="true"></span>
          <span class="bd-block bd-block-a" aria-hidden="true"></span>
          <span class="bd-block bd-block-b" aria-hidden="true"></span>
          <span class="bd-block bd-block-b" aria-hidden="true"></span>
          <span class="bd-block bd-block-a" aria-hidden="true"></span>
          <span class="bd-block bd-block-a" aria-hidden="true"></span>
          <span class="bd-block bd-block-b" aria-hidden="true"></span>
          <span class="bd-block bd-block-b" aria-hidden="true"></span>
          <span class="bd-block bd-block-a" aria-hidden="true"></span>
          <span class="bd-block bd-block-a" aria-hidden="true"></span>
          <span class="bd-block bd-block-b" aria-hidden="true"></span>
          <span class="bd-block bd-block-b" aria-hidden="true"></span>
          <span class="bd-block bd-block-a" aria-hidden="true"></span>
          <span class="bd-block bd-block-a" aria-hidden="true"></span>
          <span class="bd-block bd-block-b" aria-hidden="true"></span>
          <span class="bd-block bd-block-b" aria-hidden="true"></span>
        </div>
      </div>
    </div>
  </div>
  <figcaption>Each small block stands for 32 of the row’s 512 values. The values are identical in both batches; only the grouping moves. When three unrelated zero-valued rows join the batch, the engine can choose the bottom split, and the final rounded sum changes by a bit.</figcaption>
</figure>

The exact integers depend on the library and CPU; the property does not. [Notebook §§1–2](https://colab.research.google.com/github/ming6ao/ming6ao.github.io/blob/main/notebooks/bitwise-determinism-llm-inference.ipynb) let you reproduce both groupings and sweep the batch size.

A small numerical difference does not stay small forever. The next layer can amplify it, and at a near-tie a one-bit change can flip which token has the highest score.

## Four ways the work changes

In a real inference engine, the schedule shows up at four levels. Each level can be perfectly repeatable within one configuration and still produce a different answer when that configuration changes.

<figure class="bd-figure">
  <div class="bd-canvas">
    <div class="bd-cause-grid" role="list">
      <div class="bd-cause" role="listitem">
        <span class="bd-cause-index">01</span>
        <strong>Kernel order</strong>
        <span class="bd-cause-text">Batch shape and position change the split count and combine order.</span>
      </div>
      <div class="bd-cause" role="listitem">
        <span class="bd-cause-index">02</span>
        <strong>Batching and cache</strong>
        <span class="bd-cause-text">Chunking, padding, and cache boundaries move the block layout.</span>
      </div>
      <div class="bd-cause" role="listitem">
        <span class="bd-cause-index">03</span>
        <strong>Sampler</strong>
        <span class="bd-cause-text">Shared RNG state and unresolved ties change the draw or the cutoff.</span>
      </div>
      <div class="bd-cause" role="listitem">
        <span class="bd-cause-index">04</span>
        <strong>Train vs serve</strong>
        <span class="bd-cause-text">Two stacks use different kernels, precisions, and parallelism.</span>
      </div>
    </div>
  </div>
  <figcaption>Four places where the execution schedule enters the arithmetic. Each can be deterministic on its own; changing its inputs changes the program.</figcaption>
</figure>

### 1. The kernel chooses the reduction order

A **kernel** is the compiled routine that performs an operation, typically on a GPU. A matrix multiply divides its output into tiles, and it may divide the multiplication itself across compute units, then add the partial results together. When the batch is small, splitting the work more ways helps fill the machine. When other requests join the batch, the split count can change. The partial sums are then combined in a different grouping.

Normalization has the same behavior in miniature. With many rows, a kernel may assign one row to one compute unit and reduce that row in a fixed order. At a small batch, it may split one row across several units to use the machine. The row’s arithmetic has now changed because unrelated requests were absent.

Some kernels use atomic additions or dynamic work queues, which can also vary from run to run. Those matter particularly in backward passes and routing, but the ordinary forward pass more often fails through **shape-dependent determinism**: it is repeatable for a fixed shape, not across shapes. Splitting work across devices changes the combine order as well. The technical companion covers the kernel strategies and parallel layouts in detail. [Notebook §2](https://colab.research.google.com/github/ming6ao/ming6ao.github.io/blob/main/notebooks/bitwise-determinism-llm-inference.ipynb) demonstrates the batch effect.

### 2. Batching and caching change the boundaries

A request does not arrive as a fixed-size block of work. It arrives as tokens, and the engine decides how to group them.

During **prefill**, the engine processes the prompt in a batch of tokens. During **decode**, it generates one token per request per step, usually alongside tokens from other requests. Chunked prefill cuts a long prompt into pieces. A prefix cache reuses work for a shared prompt. Preemption may evict cached state and recompute it later. Padding fills a batch to a uniform shape. Each choice changes the shapes and boundaries seen by the kernels.

Attention is the clearest example. A blocked attention kernel processes earlier tokens in fixed-size blocks while maintaining a running maximum and running sum. If prefill uses 128-token blocks and decode uses 16-token blocks, the same query is rescaled and accumulated in a different grouping. If a cached prefix ends at token 74 and the suffix starts a fresh block table there, the additions also group differently from a run that uses blocks aligned to absolute positions.

The mathematics is the same attention operation in every case. The float32 result need not be.

A cache is allowed to remember a result. It is not allowed to change the order used to compute that result. If a prefix-cache hit returns different bits from recomputing the same prefix, the cache has become a hidden numerical input. [Notebook §3](https://colab.research.google.com/github/ming6ao/ming6ao.github.io/blob/main/notebooks/bitwise-determinism-llm-inference.ipynb) compares prefill and decode blocks and shows how aligning the cache to the absolute block grid removes one source of difference.

### 3. Sampling has shared state and ambiguous ties

Even a perfectly repeatable forward pass needs a careful sampler. At temperature zero, **greedy decoding** picks the highest-scoring token without a random draw. Other modes—temperature, top-k, and top-p sampling—use randomness to choose among tokens.

A random-number generator with mutable state is a shared resource. If request A draws from the same generator as request B, A’s random number depends on how many requests drew before it. Change the batch, reorder the queue, or preempt a request, and the same prompt with the same seed can receive different random draws.

For request-level determinism, the draws used at token position $i$ need to be a function of the request’s sampling key and position, not of the engine’s current generator state. The same idea applies to ties. Two logits can be exactly equal after rounding. Greedy selection, top-k cutoffs, and top-p thresholds then need a consistent rule, such as breaking ties by token ID. A probability cumulative sum also has to be added in a fixed order. [Notebook §4](https://colab.research.google.com/github/ming6ao/ming6ao.github.io/blob/main/notebooks/bitwise-determinism-llm-inference.ipynb) demonstrates shared-state draws, keyed draws, and interleaved requests.

### 4. Training and serving are different programs

Everything above can be fixed separately in training and inference, and the two sides can still disagree.

A trainer is built for throughput at large token counts and long sequences, with its own fused operations, sharding, and accumulation rules. An inference engine is built for latency at small batches, and often uses paged caches, fused decoding kernels, speculative decoding, quantized weights, or a different parallelism strategy. The same model definition becomes two different arithmetic programs.

The gap can enter through arithmetic order, precision boundaries, attention masks or position rules, adapter and weight loading, or outright concurrency bugs. Near a tie, it can change the selected token. In reinforcement learning it can do more: the ratio of the trainer’s probability to the sampler’s probability is an importance weight, so a small log-probability error becomes a multiplicative bias in every update.

**KL0** means zero Kullback–Leibler divergence between the trainer’s and sampler’s next-token distributions. A divergence of zero means the two distributions are identical, not merely close. Operationally, the strong version compares the log-probabilities bit for bit under matched weights, tokens, and numerical settings.

A precision example makes the stakes concrete. At a value near 2, the bfloat16 spacing is $1/64 = 0.015625$. The float32 value 2.0078125 is exactly halfway to the next bfloat16 value, so it rounds to 2.0 under ties-to-even. A logit that was uniquely highest can become tied with another, changing the top token. [Notebook §5](https://colab.research.google.com/github/ming6ao/ming6ao.github.io/blob/main/notebooks/bitwise-determinism-llm-inference.ipynb) shows the log-probability bits diverging, a tiny KL value, and the resulting tie flip.

## Making the schedule disappear

The fixes fit on one line: **every arithmetic and sampling choice must be a function of declared inputs, never of the execution schedule.**

In practice that means four rules.

1. **Fix one arithmetic order for each logical result.** The order must depend only on the values being reduced, not on batch size, batch position, or unrelated requests. A fixed reduction tree or a fixed block decomposition with a fixed combine order does this. The invariant is not “always use eight splits.” It is “the reduction tree for a logical result is a function only of that result’s reduction domain.”

2. **Let caches reuse results, not change arithmetic.** Use fixed-size cache blocks and a fixed merge order. Update the cache and page table before attention so a cached prefix sits on the same absolute block grid as a fresh computation. Mask padding into fixed slots rather than letting it reshape the reduction.

3. **Key randomness and resolve ties explicitly.** Use a counter-based generator keyed by the request, token position, and draw index. The draw index matters when a sampler consumes a variable number of random values, as rejection sampling and some speculative decoders do. Break logit ties by token ID and use a fixed summation order for probabilities.

4. **Gate on bits, and vary the schedule rather than the seed.** A pass/fail check should compare raw bits or a hash of the bit pattern. ULP distance, absolute error, and KL are diagnostics, not the gate. Run the same request with different batch neighbors, batch sizes, padding, chunk boundaries, cache hits and recomputations, preemption, and supported parallel layouts. Compare the full log-probability path, not just the final chosen token. For training and serving, compare per-token log-probabilities from both sides.

Two cautions complete the checklist. First, test correctness separately: bitwise agreement shows that two programs agree, not that either is right. A shared bug can be perfectly deterministic. Second, determinism costs performance. Fixing an arithmetic order can waste compute at a small batch, and a canonical attention path can be slower than the scheduler-selected one. The engineering goal is to optimize inside a fixed arithmetic contract, not to let load choose a different contract.

## What this does and does not guarantee

- **It does not make sampling predictable.** A deterministic sampler is a pure function of the prompt, weights, sampling parameters, and key. The same key returns the same output under any schedule; different keys still produce different samples.
- **KL0 is scoped to a matched configuration.** It covers the forward distributions when both sides use the same weights and numerical setup. Sampling randomness remains, asynchronous training has unrelated policy lag, and some architectures are harder to match than others.
- **It does not make training end to end deterministic.** KL0 constrains the forward pass. Deterministic training also needs deterministic backward kernels, gradient accumulation, synchronization order, and optimizer updates.
- **It does not imply cross-platform bitwise identity.** Hardware multiply-add behavior, compiler contraction, and approximate transcendental functions differ across generations and vendors. Pinning a stack gives a broad and useful contract; matching across platforms requires canonical arithmetic for sensitive operations and can be expensive.
- **It is not a correctness proof.** Compare against a more accurate reference and check masks, positions, adapters, and model equations separately.

The [technical companion](/posts/bitwise-determinism-llm-inference-deep-dive/) covers KL0’s scope, the full test matrix, backward-pass determinism, cross-platform limits, and performance trade-offs. The [notebook](https://colab.research.google.com/github/ming6ao/ming6ao.github.io/blob/main/notebooks/bitwise-determinism-llm-inference.ipynb) has all the experiments.

## Terms used in this guide

- **Weights:** the learned numbers that define the model.
- **Token:** a unit of text; the model generates one token at a time.
- **Logits:** the raw scores the model assigns to possible next tokens before probabilities are formed.
- **Reduction:** an operation that combines many values into one, such as a sum or maximum.
- **Kernel:** the compiled function that performs an operation, usually on a GPU.
- **Prefill and decode:** prefill processes the prompt; decode generates one output token per request per step.
- **KV cache:** stored attention keys and values for tokens already processed, reused during later steps.
- **Sampling key:** the stable per-request input that determines its random draws.
- **KL divergence:** a measure of how different two probability distributions are. Zero means identical.

The point worth keeping is simple. A temperature-zero LLM request is not nondeterministic because floating point is random; for a fixed kernel, shape, and input it is already deterministic. It becomes nondeterministic when hidden inputs—batch shape, co-batched work, chunking, cache state, device layout, random-generator position, or the training stack—enter the arithmetic. Making those choices explicit and invariant is how serving moves from “usually the same answer” to bitwise reproducibility, and how training gets a trustworthy zero to test against.
