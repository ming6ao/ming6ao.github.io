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
description: "Batching is worth roughly 16x on a T4. The scheduler that makes batching practical is worth another 2-3x, and it is the part that decides your latency. A visual walkthrough from the roofline to the scheduler loop, plus a measurement plan you can run on one free T4."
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

Batch size 1 sits at $1/203$ of the ridge point. The chip is not slow; it is starved. Every step re-reads 1.19 GB of Qwen3-0.6B weights to emit one token, which takes about 3.9 ms and caps a single stream at ~256 tokens/s.

![At batch 1, one 1.19 GB weight read produces a single token at about 3.9 ms and 256 tokens per second. At batch 64, the same read feeds 64 tokens, for 4,137 aggregate tokens per second at 15.5 ms per step.](/images/batching/decode-step.svg)

_Figure 1. One decode step at batch 1 versus batch 64 on a T4, modeled. The weight read is identical; only the number of tokens behind it changes. At batch 64 the step is 4× slower but carries 64× the work._

Batching puts more tokens behind the same read. The KV cache adds traffic in proportion to batch size, so the gain is not free forever. The roofline model turns this into a curve.

![Modeled line chart: aggregate throughput rises from 256 tokens per second at batch 1 to 4,137 at batch 64 and 4,704 at batch 128; step time rises from 3.9 to 15.5 and 27.2 milliseconds. The whole range stays below the T4 compute ridge, and 16 GB of KV budget holds about 117 thousand tokens.](/images/batching/roofline-t4.svg)

_Figure 2. Roofline model for Qwen3-0.6B fp16 at 512-token context. Throughput rises 16.2× from batch 1 to batch 64 while step time rises only from 3.9 to 15.5 ms. A 16 GB T4 holds about 117 thousand KV tokens, or 228 concurrent 512-token sessions, so compute never binds first. These are predictions from the notebook's roofline cell, not measurements._

Two things follow. First, latency per token barely moves: the step gets 4× slower while carrying 64× the work. Second, the whole useful range is still memory-bound. Compute does not become the limit until a batch of a few hundred, past what 16 GB of KV cache allows. **On this hardware, batching is nearly free until you run out of memory**, which is why paged KV caches matter as much as schedulers do.

## Static batching has two failure modes

The obvious fix is to group requests into a batch, pad them to the longest sequence, and run until the last one finishes. That is static batching, and it breaks in two ways.

**Padding waste.** A request that needs 20 tokens holds a slot for 500 because its neighbour is long. The GPU does useful work for 4% of that slot's life.

**Head-of-line blocking.** A new request cannot start until the whole batch finishes. A long request at the front of the queue delays everything behind it.

![Four timeline panels from the batching simulator, with 8 requests and batch size 4. In the closed queue, static batching holds slots idle for padding waste and finishes in 230 steps; continuous batching refills freed slots and finishes in 130. With staggered arrivals, static batching makes short requests wait behind the 400-token request, while continuous batching starts them as slots free.](/images/batching/static-vs-continuous.svg)

_Figure 3. Illustrative schedules from the same simulator, 8 requests at batch 4. Top: all requests arrive together; static padding waste is the hatched grey tail (230 vs 130 steps). Bottom: staggered arrivals; in static batching chunk 2 waits until chunk 1's longest request finishes (red is waiting for a slot), and the staggered example's p50 latency is 448 vs 95 decode steps. On the full 1,024-request run at batch 32, static keeps slots busy 41% of the time versus 96%, and median latency is 8,015 vs 3,163 steps._

Static batching is fine when every response has the same length: the batch finishes together and no slot sits idle. Real traffic is heavy-tailed, which is where the gap opens up.

That 2.34× is the scheduler's contribution at a fixed batch size, and it has a clean upper bound. Static makespan per batch is $B \cdot \mathbb{E}[\max_{i \le B} L_i]$; continuous is $\sum_i L_i$, so the ratio is $\mathbb{E}[\max_B L] / \mathbb{E}[L]$, about 2 for this distribution. It rises with output-length variance and disappears entirely at zero variance.

![Two charts over output-length coefficient of variation from 0 to 2. Left: speedup rises from 1.0 to 2.87. Right: static slot utilisation falls from 100% to 32%, while continuous stays above 92%.](/images/batching/variance-sweep.svg)

_Figure 4. Simulated at batch 32 with 1,024 requests. Speedup grows from 1.57× at a coefficient of variation of 0.25 to 2.87× at 2.0, while static slot utilisation falls from 100% to 32%; continuous stays above 92%. If every response had the same length, static batching would be nearly as good._

## What continuous batching actually changes

Continuous batching, from the Orca paper, schedules at the granularity of a single decode step instead of a whole request. At every step the engine fills free slots from the queue, and a slot is freed the instant its request emits its last token. Three mechanisms make that practical: a paged KV cache, chunked prefill, and overlapped scheduling.

![Flow diagram of one decode step. A request queue feeds a CPU scheduler that retires finished requests, frees slots, admits queued work, chunks long prefills, and builds the batch; the GPU runs it against a paged KV cache and streams tokens back. Three cards describe paged KV cache, chunked prefill, and overlapped scheduling. A footnote notes SGLang adds RadixAttention and CUDA graphs.](/images/batching/scheduler-loop.svg)

_Figure 5. One step of a continuous scheduler. Paged KV cache allocates blocks as pages rather than one contiguous worst-case buffer per request, so padding does not waste memory. Overlapped scheduling lets the CPU plan step n+1 while the GPU runs step n. Chunked prefill keeps a long prompt from freezing every decoding request._

Chunked prefill deserves its own picture. Prefill is compute-heavy; without chunking it runs as one long prefill that stops every decoding request, and tail inter-token latency spikes. Splitting it into chunks interleaved with decode costs a little throughput and buys a much smoother tail, which is why the notebook toggles it and reports p99 TPOT rather than only the mean.

![Timeline comparison. With blocking prefill, two decoding requests emit nothing for six steps while one long prefill runs, then resume. With chunked prefill, the prefill is split into six chunks that alternate with decode steps, so decode tokens arrive at a steady cadence.](/images/batching/chunked-prefill.svg)

_Figure 6. Blocking versus chunked prefill. Without chunking, a long prompt pauses every decoding request for the whole prefill and creates an inter-token latency spike. Interleaving prefill chunks with decode trades a little throughput for smoother token spacing._

SGLang adds RadixAttention, which caches shared prefixes across requests, and CUDA graphs per batch-size bucket. Both matter for real serving, and both are easy to mistake for the scheduler's work. That is why the notebook measures an arm with `--max-running-requests 1`: same engine, same kernels, batching switched off.

## Measuring it

Four arms, one request set, one model, fp16, on one T4. Each arm changes one thing.

![Four arm cards sharing one workload: HF sequential isolates the tutorial baseline; HF padded static batch isolates padding waste; SGLang with max-running-requests 1 isolates scheduler versus kernels; default SGLang tests continuous batching. The figure lists metrics and a schematic throughput-latency frontier with a latency budget line.](/images/batching/measurement-arms.svg)

_Figure 7. The four measurement arms and the comparison. The frontier on the right is a schematic, not data: the claim is that continuous batching lifts the whole curve, so the number to report is goodput at a fixed latency budget._

The controls that make the comparison defensible: exact output lengths (`ignore_eos`, or `min_new_tokens == max_new_tokens`) so no arm stops early; identical prompt sets with distinct prefixes so the radix cache cannot help; a warmup after each server start because CUDA graphs are captured at startup; and medians over repeats with p99 reported separately. All four arms run on a single T4; the notebook takes about five minutes after the one-time install.

The metric that matters is not peak throughput. At maximum concurrency, any arm that fits in memory can saturate the GPU. The metric is **throughput at a fixed latency budget** — goodput — and the shape of the throughput–latency frontier. That is where a scheduler earns its keep: it moves the whole curve, not just the rightmost point.

<!-- TODO after the T4 run: add the measured table and export the frontier plot.
| arm | tok/s | TTFT p50 | e2e p50 | e2e p99 | goodput |
| --- | ---: | ---: | ---: | ---: | ---: |
| A `hf_seq` | | n/a | | | |
| B `hf_static` | | n/a | | | |
| C `sglang_nobatch` | | | | | |
| D `sglang_continuous` | | | | | |
-->

## Where the win stops

- **Compute-bound batches.** Once FLOPs set the step time, another request only adds latency. On a T4 with a 0.6B model you run out of KV memory first; on an H100 with a 70B model you hit the compute wall much sooner.
- **Prefill-heavy traffic.** Prefill is compute-bound and does not amortize the same way, so long prompts with strict TTFT are a case for prefill/decode disaggregation, not a bigger batch.
- **Two GPUs over PCIe.** Tensor parallelism all-reduces at every layer boundary, and a T4 pair has no NVLink. For a 0.6B model, two data-parallel replicas avoid that communication entirely. The notebook stays on one T4, which is enough to separate batching from scheduling.

## Caveats

The T4 is `sm_75`: fp16 only, no bfloat16, no FlashAttention-2/3, Triton attention backend. The memory-bound regime is unusually wide here, which flatters batching relative to a modern GPU. Colab is shared and noisy, so the numbers are medians from one session, not a benchmark. The simulation ignores prefill and treats every decode step as equally expensive, which slightly overstates the scheduling gain.

What transfers is the structure: batching buys an order of magnitude, the scheduler buys a factor of two or three and protects the tail, and the frontier is set by KV memory long before it is set by FLOPs.

_Figures 1, 5, 6 and 7 are original schematics. Figures 2–4 are plotted from the modeled roofline and simulation code in the companion notebook._
