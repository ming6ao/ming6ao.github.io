---
title: "Continuous Batching: What the Scheduler Is Worth"
author: Ming Gao
pubDatetime: 2026-12-17T10:00:00-08:00
status: published
tags:
  - inference
  - serving
  - scheduling
  - gpu
description: "A visual tour of continuous batching on a T4: a roofline model predicts ~16x from batching, a CPU simulation isolates another ~2-3x from the scheduler, and a companion notebook provides the measurement plan."
---

Serving a language model one request at a time wastes most of the machine. Continuous batching fixes that by scheduling at token granularity instead of request granularity. This post separates two effects: **batching**, which puts more tokens behind the same weight read, and **scheduling**, which keeps every batch slot full.

Every number here is a **model prediction or simulation, not a GPU measurement**. A roofline model predicts about **16×** from batching on a T4; a CPU simulation puts continuous batching another **2–3×** ahead of static batching at the same batch size. The companion notebook runs the four-arm benchmark on a free T4 to measure the gap.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ming6ao/ming6ao.github.io/blob/main/notebooks/continuous-batching-t4.ipynb)

## Modeled roofline: batching is worth ~16×

At batch 1, one decode step streams all 1.19 GB of Qwen3-0.6B fp16 weights from HBM to emit a single token. Arithmetic intensity is $1$ FLOP/byte, while the T4 ridge point is about $65\,\text{TFLOPS} / 320\,\text{GB/s} \approx 203$ FLOP/byte. Batch 1 is at 0.5% of that ridge: memory-starved, not compute-starved.

![At batch 1, one 1.19 GB weight read produces one token at about 3.9 ms and 256 tokens per second. At batch 64, the same read feeds 64 tokens, for 4,137 aggregate tokens per second at 15.5 ms per step.](/images/batching/decode-step.svg)

_Figure 1. Modeled: one decode step at batch 1 versus batch 64. The weight read is identical; batch 64 puts 64 tokens behind it, trading ~4× slower steps for 64× the work._

The model prices a decode step as weight traffic plus KV-cache traffic over HBM bandwidth: $(W + b \cdot KV \cdot c) / BW$, with $W = 1.19$ GB, $KV = 112$ KiB per token, context $c = 512$, and $BW = 320$ GB/s. Compute is checked separately but never binds in this range.

![Modeled line chart: aggregate throughput rises from 256 tokens per second at batch 1 to 4,137 at batch 64 and 4,704 at batch 128; step time rises from 3.9 to 15.5 and 27.2 milliseconds. The whole range stays below the T4 compute ridge, and 16 GB of KV budget holds about 117 thousand tokens.](/images/batching/roofline-t4.svg)

_Figure 2. Modeled roofline for Qwen3-0.6B fp16. Throughput rises 16.2× from batch 1 (256 tok/s, 3.9 ms) to batch 64 (4,137 tok/s, 15.5 ms). A 16 GB T4 has KV budget for ~117k tokens, or 228 concurrent 512-token sessions, so memory runs out before compute. Predicted by the notebook's roofline cell, not measured._

## Simulated schedule: static versus continuous

Static batching pads a fixed chunk of requests to its longest member and runs until the whole chunk finishes. That causes **padding waste** (a short request holds a slot behind a long neighbour) and **head-of-line blocking** (the next chunk waits for the slowest request). Continuous batching refills a slot as soon as its request emits its last token.

The notebook's discrete-event simulation isolates the scheduler: one decode step costs exactly one time unit regardless of batch size, output lengths are seeded synthetic log-normal draws (16–512 tokens), and requests arrive either together or staggered. At 1,024 requests and batch 32, static keeps slots busy 41% of the time versus 96% for continuous, and median latency is 8,015 versus 3,163 steps.

![Four timeline panels from the batching simulator, with 8 requests and batch size 4. In the closed queue, static batching holds slots idle for padding waste and finishes in 230 steps; continuous batching refills freed slots and finishes in 130. With staggered arrivals, static batching makes short requests wait behind the 400-token request, while continuous batching starts them as slots free.](/images/batching/static-vs-continuous.svg)

_Figure 3. Simulated, 8 requests at batch 4. Top: all arrive together; gray is padding waste, and static takes 230 steps versus 130 for continuous. Bottom: staggered arrivals; red is waiting for a slot, so in static a short request waits behind chunk 1's 400-token request. The staggered example's p50 is 448 versus 95 decode steps; the 1,024-request run gives 41% versus 96% slot utilization and p50 8,015 versus 3,163._

That 2.34× is bounded. Static finishes a batch of $B$ in $\mathbb{E}[\max_B L]$ steps; continuous drains the same work in roughly $\mathbb{E}[L]$ steps per slot, so the ratio tracks $\mathbb{E}[\max_B L]/\mathbb{E}[L]$ — about 2 here. It grows with output-length variance and disappears at zero variance.

![Two charts over output-length coefficient of variation from 0 to 2. Left: speedup rises from 1.0 to 2.87. Right: static slot utilisation falls from 100% to 32%, while continuous stays above 92%.](/images/batching/variance-sweep.svg)

_Figure 4. Simulated at batch 32 with 1,024 requests. Speedup grows from 1.57× at CV 0.25 to 2.87× at CV 2.0, while static slot utilization falls from 100% to 32%; continuous stays above 92%. Uniform lengths make static nearly as good._

## What the scheduler changes

Continuous batching, from the Orca paper, schedules per decode step. Three mechanisms make it practical: a **paged KV cache** (blocks allocated as pages, not worst-case contiguous buffers), **chunked prefill** (a long prompt is split and interleaved so it does not stall decode), and **overlapped scheduling** (the CPU plans step $n+1$ while the GPU runs step $n$).

![Flow diagram of one decode step. A request queue feeds a CPU scheduler that retires finished requests, frees slots, admits queued work, chunks long prefills, and builds the batch; the GPU runs it against a paged KV cache and streams tokens back. Three cards describe paged KV cache, chunked prefill, and overlapped scheduling. A footnote notes SGLang adds RadixAttention and CUDA graphs.](/images/batching/scheduler-loop.svg)

_Figure 5. One step of a continuous scheduler. SGLang adds RadixAttention prefix caching and CUDA graphs; the notebook disables the radix cache and measures an arm with `--max-running-requests 1` to isolate batching from the engine._

## Measuring it on a T4

The notebook runs four arms on one request set, one model, fp16, one T4. Controls: exact output lengths, distinct prompt prefixes, a warmup after each server start, and medians over repeats with p99 reported separately. The metric is **goodput inside a latency budget** — throughput on the throughput–latency frontier at fixed latency — not peak throughput.

![Four arm cards sharing one workload: HF sequential isolates the tutorial baseline; HF padded static batch isolates padding waste; SGLang with max-running-requests 1 isolates scheduler versus kernels; default SGLang tests continuous batching. The figure lists metrics and a schematic throughput-latency frontier with a latency budget line.](/images/batching/measurement-arms.svg)

_Figure 6. The four arms, each changing one thing. The frontier on the right is a schematic, not measured data; the notebook computes the real one from T4 runs in about five minutes._

<!-- TODO after the T4 run: add the measured table and export the frontier plot.
| arm | tok/s | TTFT p50 | e2e p50 | e2e p99 | goodput |
| --- | ---: | ---: | ---: | ---: | ---: |
| A `hf_seq` | | n/a | | | |
| B `hf_static` | | n/a | | | |
| C `sglang_nobatch` | | | | | |
| D `sglang_continuous` | | | | | |
-->

## Where the win stops

- **Compute-bound batches.** Once FLOPs set the step time, another request only adds latency. A T4 with 0.6B hits KV memory first; an H100 with 70B hits compute much sooner.
- **Prefill-heavy traffic.** Prefill is compute-bound and does not amortize the same way. Long prompts with strict TTFT call for prefill/decode disaggregation, not a bigger batch.
- **Two GPUs over PCIe.** Tensor parallelism all-reduces at every layer boundary and a T4 pair has no NVLink; two data-parallel replicas avoid that. The notebook stays on one T4, which is enough to separate batching from scheduling.

## Caveats

The T4 is `sm_75`: fp16 only, no bfloat16, no FlashAttention-2/3. That makes the memory-bound regime unusually wide and flatters batching relative to a modern GPU. The roofline ignores kernel overhead and sampling; the simulation ignores prefill and per-step cost differences. Both are predictions, not measurements. Colab is shared and noisy, so any measured numbers will be medians from one session, not a benchmark.

What transfers is the structure: batching buys an order of magnitude, the scheduler buys a factor of two or three and protects the tail, and KV memory sets the frontier long before FLOPs.

_Figures 1, 5 and 6 are original schematics. Figures 2–4 are plotted from the modeled roofline and simulation code in the companion notebook._
