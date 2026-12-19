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
description: "A visual tour of continuous batching on a T4: a roofline model predicts about 16 times from batching, a CPU simulation isolates another 2 to 3 times from the scheduler, and two companion notebooks cover the model and a T4 benchmark."
---

Serving a language model one request at a time wastes most of the machine. Continuous batching schedules at token granularity instead of request granularity. This post separates **batching** (more tokens behind one weight read) from **scheduling** (keeping every slot full).

> [!NOTE]
> All numbers are predictions or simulations, not GPU measurements. A roofline model predicts about **16×** from batching on a T4. A simulation adds another **2–3×** for continuous scheduling. The [model notebook](https://colab.research.google.com/github/ming6ao/ming6ao.github.io/blob/main/notebooks/continuous-batching-t4.ipynb) reproduces the numbers. The [benchmark notebook](https://colab.research.google.com/github/ming6ao/ming6ao.github.io/blob/main/notebooks/continuous-batching-t4-benchmark.ipynb) runs the four arms on one T4.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ming6ao/ming6ao.github.io/blob/main/notebooks/continuous-batching-t4.ipynb)

## Roofline: batching

At batch 1, one decode step streams 1.19 GB of Qwen3-0.6B fp16 weights from high-bandwidth memory (HBM) to emit one token. Arithmetic intensity is $1$ FLOP/byte, far below the T4 ridge point of $65\,\text{TFLOPS} / 320\,\text{GB/s} \approx 203$ FLOP/byte. Batch 1 is memory-starved, not compute-starved.

![At batch 1, one 1.19 GB weight read produces one token at about 3.9 ms and 256 tokens per second. At batch 64, the same read feeds 64 tokens, for 4,137 aggregate tokens per second at 15.5 ms per step.](/images/batching/decode-step.svg)

_Figure 1. Modeled: one decode step at batch 1 versus batch 64. The weight read is identical. Batch 64 puts 64 tokens behind it and trades ~4× slower steps for 64× the work._

The model prices a decode step as weight plus key-value (KV) cache traffic over HBM bandwidth: $(W + b \cdot KV \cdot c) / BW$, with $W = 1.19$ GB, $KV = 112$ KiB per token, context $c = 512$, and $BW = 320$ GB/s. Compute never binds in this range.

![Modeled line chart: aggregate throughput rises from 256 tokens per second at batch 1 to 4,137 at batch 64 and 4,704 at batch 128. Step time rises from 3.9 to 15.5 and 27.2 milliseconds. The whole range stays below the T4 compute ridge. A 16 GB T4 holds about 117 thousand tokens in its key-value cache.](/images/batching/roofline-t4.svg)

_Figure 2. Modeled: throughput rises 16.2× from batch 1 (256 tokens per second) to batch 64 (4,137 tokens per second). The range stays memory-bound: a 16 GB T4 has key-value budget for about 117k tokens, or 228 concurrent 512-token sessions._

## Simulation: scheduling

Static batching pads a fixed chunk of requests to its longest member and runs until the whole chunk finishes. This causes **padding waste** and **head-of-line blocking**. Continuous batching refills a slot as soon as its request emits its last token.

The simulation isolates the scheduler. One decode step costs one time unit regardless of batch size. The simulation draws seeded log-normal output lengths from 16 to 512 tokens. At 1,024 requests and batch 32, static keeps slots busy 41% of the time versus 96% for continuous. Median latency is 8,015 versus 3,163 steps.

![Four timeline panels from the batching simulator, with 8 requests and batch size 4. In the closed queue, static batching holds slots idle for padding waste and finishes in 230 steps; continuous batching refills freed slots and finishes in 130. With staggered arrivals, static batching makes short requests wait behind the 400-token request, while continuous batching starts them as slots free.](/images/batching/static-vs-continuous.svg)

_Figure 3. Simulated: 8 requests at batch 4. Static takes 230 steps versus 130 for continuous. With staggered arrivals, a short request waits behind the 400-token request; median latency is 448 versus 95 steps._

The 2.34× gain has a bound. Static finishes a batch of $B$ requests in $\mathbb{E}[\max_B L]$ steps. Continuous drains the same work in roughly $\mathbb{E}[L]$ steps per slot. The ratio tracks $\mathbb{E}[\max_B L]/\mathbb{E}[L]$ and grows with output-length variance.

![Two charts over output-length coefficient of variation from 0 to 2. Left: speedup rises from 1.0 to 2.87. Right: static slot use falls from 100% to 32%, while continuous stays above 92%.](/images/batching/variance-sweep.svg)

_Figure 4. Simulated at batch 32, 1,024 requests. Speedup grows from 1.57× at coefficient of variation (CV) 0.25 to 2.87× at CV 2.0. Static slot use falls from 100% to 32%; continuous stays above 92%._

## How the scheduler works

Continuous batching schedules one token per request at every decode step. Three mechanisms make it practical:

- A **paged KV cache** allocates cache blocks as pages, not as worst-case contiguous buffers.
- **Chunked prefill** splits a long prompt and interleaves its parts so it does not stall decode.
- **Overlapped scheduling** lets the CPU plan step $n+1$ while the GPU runs step $n$.

The [Orca paper](https://www.usenix.org/conference/osdi22/presentation/yu) introduced this design. SGLang adds RadixAttention prefix caching and CUDA graphs. The benchmark notebook disables the radix cache and includes an arm with `--max-running-requests 1` to isolate batching from the engine.

## Measure the four arms on a T4

The [benchmark notebook](https://colab.research.google.com/github/ming6ao/ming6ao.github.io/blob/main/notebooks/continuous-batching-t4-benchmark.ipynb) runs four arms on one request set, one model, fp16, and one T4:

| Arm                   | Change                     |
| --------------------- | -------------------------- |
| A `hf_seq`            | one request at a time      |
| B `hf_static`         | padded static batches      |
| C `sglang_nobatch`    | `--max-running-requests 1` |
| D `sglang_continuous` | default scheduler          |

Controls: exact output lengths, distinct prompt prefixes, a warmup after each server start, and medians over repeats. The script reports the 99th percentile (p99) separately. The metric is **goodput** inside a latency budget: requests that meet the budget per second, not peak throughput.

The Hugging Face arms do not stream, so they report end-to-end latency only. The SGLang arms report time to first token (TTFT) and time per output token (TPOT). The budget is TTFT ≤ 1 s and TPOT ≤ 0.1 s for SGLang, or end-to-end ≤ 2 s for Hugging Face. The benchmark notebook needs a T4 and has no saved outputs. Run it on one T4 to compare the arms.

## Limits

- **Compute-bound batches.** Once compute sets the step time, another request only adds latency. A T4 with a 0.6B model hits KV memory first. An H100 with a 70B model hits compute much sooner.
- **Prefill-heavy traffic.** Prefill is compute-bound and does not amortize the same way. Long prompts with strict TTFT call for prefill and decode disaggregation, not a bigger batch.
- **Two GPUs over PCIe.** Tensor parallelism all-reduces at every layer boundary, and a T4 pair has no NVLink. Two data-parallel replicas avoid that cost. The benchmark stays on one T4.

The T4 is `sm_75`: fp16 only, no bfloat16, no FlashAttention-2 or FlashAttention-3. That range flatters batching relative to a modern GPU. The roofline ignores kernel overhead and sampling. The simulation ignores prefill and per-step cost differences. Colab shares hardware and adds noise, so the benchmark reports medians from one session, not a benchmark.

## What to remember

Batching buys an order of magnitude. The scheduler buys a factor of two or three and protects the tail. Key-value memory sets the frontier long before compute does.

_Figure 1 is an original schematic. Figures 2–4 illustrate the modeled roofline and the simulation from the companion notebook._
