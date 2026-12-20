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
description: "A visual tour of continuous batching on a T4: a roofline model predicts about 16 times from batching, a CPU simulation isolates 2 to 3 times from the scheduler, and a T4 benchmark measures 6.6 times goodput from continuous batching."
---

Serving a language model one request at a time wastes most of the machine. Continuous batching schedules at token granularity instead of request granularity. This post separates **batching** (more tokens behind one weight read) from **scheduling** (keeping every slot full).

> [!NOTE]
> The roofline model and scheduling simulation are predictions, not GPU measurements. The [model notebook](https://colab.research.google.com/github/ming6ao/ming6ao.github.io/blob/main/notebooks/continuous-batching-t4.ipynb) reproduces those numbers: batching predicts about **16×** on a T4, and continuous scheduling adds another **2–3×**. The [benchmark notebook](https://colab.research.google.com/github/ming6ao/ming6ao.github.io/blob/main/notebooks/continuous-batching-t4-benchmark.ipynb) runs four arms on one T4; there, continuous batching delivers **6.6×** the goodput of the same SGLang engine limited to one running request.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ming6ao/ming6ao.github.io/blob/main/notebooks/continuous-batching-t4.ipynb)

## Roofline: batching

At batch 1, one decode step streams 1.19 GB of Qwen3-0.6B fp16 weights from high-bandwidth memory (HBM) to emit one token. Arithmetic intensity is $1$ FLOP/byte, far below the T4 ridge point of $65\,\text{TFLOPS} / 320\,\text{GB/s} \approx 203$ FLOP/byte. Batch 1 is memory-starved, not compute-starved.

> [!DEFINITION] Roofline and decode
> The roofline model bounds throughput by memory bandwidth and compute peak. Arithmetic intensity is FLOPs divided by bytes moved. The ridge point is the intensity where memory bandwidth and compute peak meet. A decode step produces one output token for each active request. The KV cache stores attention keys and values for processed tokens. FP16 is a 16-bit floating-point format.

![At batch 1, one 1.19 GB weight read produces one token at about 3.9 ms and 256 tokens per second. At batch 64, the same read feeds 64 tokens, for 4,137 aggregate tokens per second at 15.5 ms per step.](/images/batching/decode-step.svg)

_Figure 1. Modeled: one decode step at batch 1 versus batch 64. The weight read is identical. Batch 64 puts 64 tokens behind it and trades ~4× slower steps for 64× the work._

The model prices a decode step as weight plus key-value (KV) cache traffic over HBM bandwidth: $(W + B \cdot KV \cdot c) / BW$. All sizes are in bytes, except $BW$: $W = 1.19$ GB is the weight size, and $KV = 112$ KiB is the cache size per token. The context length is $c = 512$ tokens, the batch size is $B$, and the HBM bandwidth is $BW = 320$ GB/s. Compute never binds in this range.

![Modeled line chart: aggregate throughput rises from 256 tokens per second at batch 1 to 4,137 at batch 64 and 4,704 at batch 128. Step time rises from 3.9 to 15.5 and 27.2 milliseconds. The whole range stays below the T4 compute ridge. A 16 GB T4 holds about 117 thousand tokens in its key-value cache.](/images/batching/roofline-t4.svg)

_Figure 2. Modeled: throughput rises 16.2× from batch 1 (256 tokens per second) to batch 64 (4,137 tokens per second). The range stays memory-bound: a 16 GB T4 has key-value budget for about 117k tokens, or 228 concurrent 512-token sessions._

## Simulation: scheduling

Static batching pads a fixed chunk of requests to its longest member and runs until the whole chunk finishes. This causes **padding waste** and **head-of-line blocking**. Continuous batching refills a slot as soon as its request emits its last token.

The simulation isolates the scheduler. One decode step costs one time unit regardless of batch size. The simulation draws seeded log-normal output lengths from 16 to 512 tokens. At 1,024 requests and batch 32, static batching keeps slots busy 41% of the time versus 96% for continuous batching. Median latency is 8,015 versus 3,163 steps.

![Four timeline panels from the batching simulator, with 8 requests and batch size 4. In the closed queue, static batching holds slots idle for padding waste and finishes in 230 steps; continuous batching refills freed slots and finishes in 130. With staggered arrivals, static batching makes short requests wait behind the 400-token request, while continuous batching starts them as slots free.](/images/batching/static-vs-continuous.svg)

_Figure 3. Simulated: 8 requests at batch 4. Static batching takes 230 steps versus 130 for continuous batching. With staggered arrivals, a short request waits behind the 400-token request; median latency is 448 versus 95 steps._

The 2.34× gain has a limit. Static batching finishes a batch of $B$ requests in $\mathbb{E}[\max_B L]$ steps, the time of the longest request in the batch. Continuous batching drains the same work in about $\mathbb{E}[L]$ steps per slot, the time of an average request. The speedup tracks the ratio $\mathbb{E}[\max_B L]/\mathbb{E}[L]$. That ratio grows when output lengths vary more.

![Two charts over output-length coefficient of variation from 0 to 2. Left: speedup rises from 1.0 to 2.87. Right: static batching slot use falls from 100% to 32%, while continuous batching stays above 92%.](/images/batching/variance-sweep.svg)

_Figure 4. Simulated at batch 32, 1,024 requests. Speedup grows from 1.57× at coefficient of variation (CV) 0.25 to 2.87× at CV 2.0. Static batching slot use falls from 100% to 32%; continuous batching stays above 92%._

## How the scheduler works

Continuous batching schedules one token per request at every decode step. Three mechanisms make it practical:

- A **paged KV cache** allocates cache blocks as pages, not as worst-case contiguous buffers.
- **Chunked prefill** splits a long prompt and interleaves its parts so it does not stall decode.
- **Overlapped scheduling** lets the CPU plan step $n+1$ while the GPU runs step $n$.

> [!DEFINITION] Prefill and scheduling
> Prefill is the pass that processes the input prompt. Decode is the pass that emits output tokens. Chunked prefill splits a long prompt into parts. Overlapped scheduling plans the next step on the CPU while the GPU runs the current step.

The [Orca paper](https://www.usenix.org/conference/osdi22/presentation/yu) introduced this design. SGLang adds RadixAttention prefix caching and CUDA graphs.

## Results on a T4

Measured on one Tesla T4 with Qwen/Qwen3-0.6B in fp16, using the [benchmark notebook](https://colab.research.google.com/github/ming6ao/ming6ao.github.io/blob/main/notebooks/continuous-batching-t4-benchmark.ipynb) (SGLang 0.4.10.post2, Triton 3.4.0, `--disable-radix-cache`, 32 seeded requests, medians over repeats in one Colab session). The arms shown are Hugging Face padded static batches (`hf_static`), SGLang with `--max-running-requests 1` (`sglang_nobatch`), and SGLang continuous batching (`sglang_continuous`). Goodput counts requests inside the latency budget (SGLang: TTFT ≤ 1 s and TPOT ≤ 0.1 s; Hugging Face: end-to-end ≤ 2 s).

The Hugging Face sequential arm (`hf_seq`) is not shown: its original implementation accidentally placed all requests in one padded batch instead of running them one at a time, so those numbers were invalid. The loop is fixed in the notebook; this section will include the corrected baseline after a rerun.

| Arm                                 | Concurrency | Throughput (tok/s) | Median end-to-end (s) | p99 end-to-end (s) | Goodput (req/s) | In budget |
| ----------------------------------- | ----------: | -----------------: | --------------------: | -----------------: | --------------: | --------: |
| Hugging Face padded static batching |           4 |                 49 |                 15.68 |              31.34 |           0.000 |        0% |
| Hugging Face padded static batching |          16 |                151 |                 21.04 |              25.73 |           0.000 |        0% |
| Hugging Face padded static batching |          32 |                204 |                 32.00 |              32.15 |           0.000 |        0% |
| SGLang one running request          |           1 |                127 |                  1.52 |               4.05 |           0.622 |      100% |
| SGLang one running request          |          16 |                127 |                 24.44 |              29.91 |           0.019 |        3% |
| SGLang continuous batching          |           1 |                127 |                  1.52 |               4.05 |           0.622 |      100% |
| SGLang continuous batching          |           4 |                380 |                  1.93 |               5.21 |           1.865 |      100% |
| SGLang continuous batching          |          16 |                795 |                  3.24 |               7.56 |           3.906 |      100% |
| SGLang continuous batching          |          32 |                834 |                  4.08 |               7.80 |           4.098 |      100% |

**Key results**

- Continuous batching raises SGLang goodput **6.6×** over `--max-running-requests 1` (0.622 to 4.098 req/s).
- The best goodput is **4.098 req/s** for SGLang continuous batching at 32 concurrent requests, with median end-to-end latency **4.08 s** (p99 7.80 s).
- At 16 concurrent requests, continuous batching already reaches **3.906 req/s** with 100% of requests in budget at **3.24 s** median latency; going to 32 adds only 5% goodput while median latency rises 26%.
- Hugging Face padded static batching never meets the 2 s end-to-end budget. At batch 4 it is slower than sequential decoding (49 vs 123 tok/s) because padding to the longest request wastes work.

Read the two engine families separately: SGLang's goodput uses a token-level budget, while the Hugging Face arm uses a 2 s end-to-end budget because it does not stream. A request can meet TTFT and TPOT while its end-to-end latency exceeds 2 s, so the "in budget" percentages are not directly comparable across families. The `sglang_nobatch` versus `sglang_continuous` comparison is the apples-to-apples scheduler test.

![Throughput-latency frontier on log-log axes. Hugging Face padded static batching improves from 49 tok/s at 15.7 s to 204 tok/s at 32 s. SGLang with one running request stays flat at 127 tok/s, stretching from 1.5 s at concurrency 1 to 24.4 s at concurrency 16. SGLang continuous batching climbs from the same 1.5 s, 127 tok/s point to 380 tok/s at 1.9 s, 795 tok/s at 3.2 s, and 834 tok/s at 4.1 s.](/images/batching/frontier.svg)

_Figure 5. Measured on one T4: useful output throughput against median end-to-end latency, log scales. Lines connect each arm's concurrency sweep; at concurrency 1 the SGLang one-running-request and continuous-batching points coincide (127 tok/s, 1.52 s)._

## Limits

- **Compute-bound batches.** Once compute sets the step time, another request only adds latency. A T4 with a 0.6B model hits KV memory first. An H100 with a 70B model hits compute much sooner.
- **Prefill-heavy traffic.** Prefill is compute-bound and does not amortize the same way. Long prompts with strict time-to-first-token (TTFT) requirements call for prefill and decode disaggregation, not a bigger batch.
- **Two GPUs over PCIe.** Tensor parallelism all-reduces at every layer boundary, and a T4 pair has no NVLink. Two data-parallel replicas avoid that cost. The benchmark stays on one T4.

> [!DEFINITION] Parallelism and disaggregation
> Prefill and decode disaggregation runs prefill and decode on separate workers. Tensor parallelism splits each layer across devices. Data parallelism runs full model copies on different batches. An all-reduce sums partial results across devices. NVLink is a high-bandwidth GPU interconnect.

## What to remember

The roofline predicts an order of magnitude from batching, and the simulation puts continuous scheduling 2–3× ahead of static batching. On the T4, continuous batching delivers **6.6×** the goodput of the same engine limited to one running request and keeps every request inside its token-level latency budget up to 32 concurrent requests. Key-value memory sets the frontier long before compute does.

_Figure 1 is an original schematic. Figures 2–4 illustrate the modeled roofline and the simulation from the companion notebook. Figure 5 and the table report measured results from the benchmark notebook on one T4._
