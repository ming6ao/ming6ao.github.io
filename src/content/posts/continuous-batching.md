---
title: "Continuous Batching: What the Scheduler Is Worth"
author: Ming Gao
pubDatetime: 2026-12-17T10:00:00-08:00
status: draft
tags:
  - inference
  - serving
  - scheduling
  - gpu
description: "Batching is worth roughly 16x on a T4. The scheduler that makes batching practical is worth another 2-3x, and it is the part that decides your latency. A roofline argument, a scheduler simulation, and a measurement plan you can run on one free T4."
---

Serving a language model one request at a time wastes most of the machine. That is well known. What is less often separated is _why_: how much of the gain comes from putting more work behind the same weight read, and how much comes from the scheduler that decides which work goes there.

The two numbers are different, and conflating them makes the engineering look magical. On a Tesla T4 with a 0.6B model, the roofline says batching is worth about **16×**. The simulation puts the scheduler at another **2–3×** on top — and the scheduler is also what keeps tail latency from collapsing under load.

Run the experiments yourself:

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ming6ao/ming6ao.github.io/blob/main/notebooks/continuous-batching-t4.ipynb)

## A T4 at batch 1 is using 0.5% of itself

A decode step is a stack of matrix–vector products. For $P$ parameters in fp16, it moves $2P$ bytes to produce one token, so its arithmetic intensity is

$$
I = \frac{2P}{2P} = 1\ \text{FLOP/byte}.
$$

The T4 has 320 GB/s of HBM bandwidth and 65 TFLOPS of fp16 tensor-core throughput, which puts its ridge point at

$$
I^{*} = \frac{65 \times 10^{12}}{320 \times 10^{9}} \approx 203\ \text{FLOP/byte}.
$$

Batch size 1 sits at $1/203$ of the ridge point. The chip is not slow; it is starved. Every step re-reads 1.19 GB of Qwen3-0.6B weights to emit one token, which takes 3.7 ms and caps a single stream at ~256 tokens/s.

Batching puts more tokens behind the same read. The KV cache adds traffic in proportion to batch size, so the gain is not free forever:

| batch | step time | aggregate tokens/s | vs batch 1 |
| ----: | --------: | -----------------: | ---------: |
|     1 |   3.91 ms |                256 |       1.0× |
|     8 |   5.19 ms |              1,541 |       6.0× |
|    32 |   9.60 ms |              3,334 |      13.0× |
|    64 |  15.47 ms |              4,137 |      16.2× |

Two things follow. First, latency per token barely moves: the step gets 4× slower while carrying 64× the work. Second, the whole useful range is still memory-bound. Compute does not become the limit until a batch of a few hundred, past what 16 GB of KV cache allows. **On this hardware, batching is nearly free until you run out of memory**, which is why paged KV caches matter as much as schedulers do.

## Static batching has two failure modes

The obvious fix is to group requests into a batch, pad them to the longest sequence, and run until the last one finishes. That is static batching, and it breaks in two ways.

**Padding waste.** A request that needs 20 tokens holds a slot for 500 because its neighbour is long. The GPU does useful work for 4% of that slot's life.

**Head-of-line blocking.** A new request cannot start until the whole batch finishes. A long request at the front of the queue delays everything behind it.

Both are visible in a discrete-event simulation that costs a few seconds on CPU. With 1,024 requests, log-normal output lengths, and a batch of 32, static batching keeps slots busy 41% of the time. Continuous batching reaches 96%. Median request latency is 8,015 versus 3,163 decode steps.

A small staggered-arrival example shows the second failure mode on its own: median latency is 448 versus 95 decode steps, because the static schedule makes short requests wait for long neighbours.

That 2.34× is the scheduler's contribution at a fixed batch size, and it has a clean upper bound. Static makespan per batch is $B \cdot \mathbb{E}[\max_{i \le B} L_i]$; continuous is $\sum_i L_i$, so the ratio is $\mathbb{E}[\max_B L] / \mathbb{E}[L]$, which is about 2 for this distribution. It rises with output-length variance — 1.6× at a coefficient of variation of 0.25, 2.9× at 2.0 — and disappears entirely at zero variance. If every response had the same length, static batching would be nearly as good.

## What continuous batching actually changes

Continuous batching, from the Orca paper, schedules at the granularity of a single decode step instead of a whole request. At every step the engine fills free slots from the queue, and a slot is freed the instant its request emits its last token. Three mechanisms make that practical:

- **Paged KV cache.** Cache blocks are allocated in pages rather than contiguous per-request buffers, so a batch can mix sequences of different lengths without pre-allocating the worst case. This is what removes the memory waste that padding causes.
- **Chunked prefill.** A long prompt is split into chunks that are interleaved with decode steps, so a prefill does not freeze every running request. It costs a little throughput and buys a lot of tail inter-token latency (ITL).
- **Overlapped scheduling.** The CPU schedules step $n+1$ while the GPU executes step $n$, so scheduler overhead does not appear as GPU idle time.

SGLang adds RadixAttention, which caches shared prefixes across requests, and CUDA graphs per batch-size bucket. Both matter for real serving, and both are easy to mistake for the scheduler's work. That is why the notebook measures an arm with `--max-running-requests 1`: same engine, same kernels, batching switched off.

## Measuring it

Four arms, one request set, one model, fp16:

| arm | engine                                | batching   | isolates              |
| --- | ------------------------------------- | ---------- | --------------------- |
| A   | `transformers`, one request at a time | none       | the tutorial baseline |
| B   | `transformers`, padded static batch   | static     | padding waste         |
| C   | SGLang, `max-running-requests 1`      | none       | scheduler vs kernels  |
| D   | SGLang, default                       | continuous | the claim             |

The controls that make the comparison defensible: exact output lengths (`ignore_eos`, or `min_new_tokens == max_new_tokens`) so no arm stops early; identical prompt sets with distinct prefixes so the radix cache cannot help; a warmup after each server start because CUDA graphs are captured at startup; and medians over repeats with p99 reported separately. All four arms run on a single T4; the notebook takes about five minutes after the one-time install.

The metric that matters is not peak throughput. At maximum concurrency, any arm that fits in memory can saturate the GPU. The metric is **throughput at a fixed latency budget** — goodput — and the shape of the throughput–latency frontier. That is where a scheduler earns its keep: it moves the whole curve, not just the rightmost point.

<!-- TODO after the T4 run: replace the modeled numbers above with the measured table.
| arm | tok/s @ 2 s p50 | p50 e2e | p99 e2e | TTFT p50 |
| --- | ---: | ---: | ---: | ---: |
| A `hf_seq` | | | | n/a |
| B `hf_static` | | | | n/a |
| C `sglang_nobatch` | | | | |
| D `sglang_continuous` | | | | |
-->

## Where the win stops

- **Compute-bound batches.** Once FLOPs set the step time, another request only adds latency. On a T4 with a 0.6B model you run out of KV memory first; on an H100 with a 70B model you hit the compute wall much sooner.
- **Prefill-heavy traffic.** Prefill is compute-bound and does not amortize the same way, so long prompts with strict TTFT are a case for prefill/decode disaggregation, not a bigger batch.
- **Two GPUs over PCIe.** Tensor parallelism all-reduces at every layer boundary, and a T4 pair has no NVLink. For a 0.6B model, two data-parallel replicas avoid that communication entirely. The notebook stays on one T4, which is enough to separate batching from scheduling.

## Caveats

The T4 is `sm_75`: fp16 only, no bfloat16, no FlashAttention-2/3, Triton attention backend. The memory-bound regime is unusually wide here, which flatters batching relative to a modern GPU. Colab is shared and noisy, so the numbers are medians from one session, not a benchmark. The simulation ignores prefill and treats every decode step as equally expensive, which slightly overstates the scheduling gain.

What transfers is the structure: batching buys an order of magnitude, the scheduler buys a factor of two or three and protects the tail, and the frontier is set by KV memory long before it is set by FLOPs.
