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
description: "Why decode is memory-bound, how paged KV cache, chunked prefill, and overlapped scheduling keep the GPU busy, and a T4 benchmark where continuous batching raises goodput 6.6 times."
---

Serving a language model one request at a time leaves most of the machine idle. **Batching** puts more tokens behind each weight read; **continuous batching** adds a scheduler that keeps every slot full as requests arrive and finish. On one T4, continuous batching raised <abbr title="Requests per second that finish inside the latency budget, rather than raw token throughput.">goodput</abbr> **6.6×** over the same SGLang engine limited to one running request.

<div class="notebook-actions" role="group" aria-label="Companion notebooks">
  <a class="notebook-button" href="https://colab.research.google.com/github/ming6ao/ming6ao.github.io/blob/main/notebooks/continuous-batching-t4.ipynb" target="_blank" rel="noopener noreferrer"><span class="notebook-button-title">Open simulation notebook ↗</span><span class="notebook-button-meta">CPU-only · runs in seconds</span></a>
  <a class="notebook-button" href="https://colab.research.google.com/github/ming6ao/ming6ao.github.io/blob/main/notebooks/continuous-batching-t4-benchmark.ipynb" target="_blank" rel="noopener noreferrer"><span class="notebook-button-title">Open benchmark notebook ↗</span><span class="notebook-button-meta">One T4 · about 5–10 minutes</span></a>
</div>

> [!NOTE] Benchmark setup
> One Tesla T4 with Qwen/Qwen3-0.6B in <abbr title="16-bit floating-point format used for model weights and activations.">fp16</abbr>, 32 seeded requests, medians over repeats in one Colab session. Both SGLang arms use the same streaming budget: <abbr title="Time to first token: latency from request start until the first streamed output token.">TTFT</abbr> ≤ 1 s and <abbr title="Time per output token: average latency between consecutive streamed tokens during decode.">TPOT</abbr> ≤ 0.1 s. The [benchmark notebook](https://colab.research.google.com/github/ming6ao/ming6ao.github.io/blob/main/notebooks/continuous-batching-t4-benchmark.ipynb) has the full setup.

![Throughput-latency frontier on log-log axes. SGLang with one running request stays flat at 127 tok/s, from 1.52 s at concurrency 1 to 24.44 s at concurrency 16. SGLang continuous batching climbs from 1.52 s and 127 tok/s to 380 tok/s at 1.93 s, 795 tok/s at 3.24 s, and 834 tok/s at 4.08 s. Horizontal whiskers extend from each median to p99 latency, reaching 29.91 s for one running request at concurrency 16 and 7.80 s for continuous batching at concurrency 32. The hollow point for one running request at concurrency 16 is below the goodput threshold (3% in budget); all other points are filled (100% in budget).](/images/batching/frontier.svg)

_Figure 1. Throughput-latency frontier on one T4 comparing SGLang limited to one running request with continuous batching; filled markers meet the goodput threshold and hollow markers fall below it._

**Key results**

- **Continuous batching delivers the best frontier.** At 32 concurrent requests it reaches 834 tok/s at 4.08 s median latency; SGLang with one running request stays at 127 tok/s and stretches to 24.44 s at concurrency 16 (Figure 1).
- **Goodput scales with concurrency.** Continuous batching climbs from 0.622 req/s at concurrency 1 to 3.906 at 16 and 4.098 at 32, all 100% in budget. One running request falls from 0.622 req/s at concurrency 1 to 0.019 req/s at 16, where only 3% of requests are in budget (Figure 1).

## Why batching helps

Each <abbr title="The generation pass that emits one output token per active request per step.">decode</abbr> step streams the model weights from <abbr title="High-bandwidth memory: the GPU memory that holds model weights and the KV cache.">HBM</abbr> to produce one token per active request. At batch 1, the <abbr title="FLOPs performed per byte of memory traffic.">arithmetic intensity</abbr> is about 1 FLOP/byte, far below a T4's <abbr title="The arithmetic intensity where memory bandwidth and compute peak deliver equal throughput.">ridge point</abbr>. The GPU is memory-starved, not compute-starved, and the same weight read can feed many more tokens.

The <abbr title="A performance model that bounds throughput by memory bandwidth and compute peak.">roofline model</abbr> predicts that batching 64 requests raises aggregate throughput about **16×** on a T4 (256 to 4,137 tokens/s). Memory still sets the ceiling: a 16 GB T4 holds about 117k tokens of <abbr title="Key-value cache: attention keys and values stored for processed tokens and reused at every decode step.">KV cache</abbr>, or 228 concurrent 512-token sessions.

> [!NOTE] Roofline details
> The [simulation notebook](https://colab.research.google.com/github/ming6ao/ming6ao.github.io/blob/main/notebooks/continuous-batching-t4.ipynb) derives both numbers and includes the full T4 memory-budget calculation.

## Simulation: static vs continuous batching

Static batching pads a fixed chunk of requests to the longest member and holds every slot until the chunk finishes. That wastes compute on <abbr title="Tokens padded beyond a request's actual output length.">padding waste</abbr> and creates <abbr title="A short request waits for earlier, longer work in the same batch to finish.">head-of-line blocking</abbr>: a short request waits behind its longest neighbor. Continuous batching schedules at token granularity, refilling a slot as soon as a request emits its last token.

![Four timeline panels from the batching simulator, with 8 requests and batch size 4. In the closed queue, static batching holds slots idle for padding waste and finishes in 230 steps; continuous batching refills freed slots and finishes in 130. With staggered arrivals, static batching makes short requests wait behind the 400-token request, while continuous batching starts them as slots free.](/images/batching/static-vs-continuous.svg)

_Figure 2. Simulated: 8 requests at batch 4. Static batching takes 230 steps versus 130 for continuous batching. With staggered arrivals, a short request waits behind the 400-token request; median latency is 448 versus 95 steps._

Simulated at batch 32 with 1,024 requests, continuous batching keeps slots busy 96% of the time versus 41% for static batching and cuts median latency from 8,015 to 3,163 steps.

> [!NOTE] Simulation setup
> One decode step costs one time unit regardless of batch size. Output lengths are seeded log-normal values from 16 to 512 tokens; the variance sweep grows the speedup from roughly 1.6× to 2.9×. The [simulation notebook](https://colab.research.google.com/github/ming6ao/ming6ao.github.io/blob/main/notebooks/continuous-batching-t4.ipynb) has the code.

## How continuous batching works

Continuous batching needs more than a refill policy. Three systems ideas make token-level scheduling practical.

### Paged KV cache

Reserving a worst-case contiguous cache region for each request wastes memory: a request that stops at 200 tokens may have reserved room for 2,000. A <abbr title="KV cache split into fixed-size blocks allocated on demand, like virtual memory pages.">paged KV cache</abbr> splits the cache into fixed-size blocks allocated on demand. Each request keeps a <abbr title="Per-request index mapping logical token blocks to physical KV-cache pages.">block table</abbr> that maps its logical token blocks to physical pages, so memory grows with actual sequence length and free pages do not need to be contiguous. Requests with a shared prefix can also point at the same physical page.

![Left: two requests reserve eight contiguous KV cache blocks each, but use only three and four, leaving nine blocks reserved and idle. Right: block tables map the requests' logical blocks to pages P0 through P6, leaving nine pages free.](/images/batching/paged-kv-cache.svg)

_Figure 3. Schematic: contiguous worst-case reservation versus paged allocation. Each request allocates only the pages it uses; the block table supplies their order._

### Chunked prefill

<abbr title="The pass that processes the input prompt before the first output token.">Prefill</abbr> processes the input prompt and is compute-heavy; decode emits one token per active request and is memory-heavy. If a long prompt runs as one unpreemptable step, every active decode request waits behind it and inter-token latency spikes. <abbr title="Splitting a long prompt into smaller chunks scheduled alongside decode steps.">Chunked prefill</abbr> splits the prompt into smaller chunks and schedules them alongside decode tokens within a per-step <abbr title="Maximum number of prefill plus decode tokens scheduled in one GPU step.">token budget</abbr>. Other requests keep streaming while the long prompt is processed over several steps.

![Two GPU step timelines. Top: a long prompt prefill occupies four step-times and blocks decode for two active requests. Bottom: the same prompt is split into four chunks scheduled in steps four through seven alongside decode tokens, so the other requests keep emitting tokens every step.](/images/batching/chunked-prefill.svg)

_Figure 4. Schematic: an unchunked prefill stalls decode for every active request, while chunked prefill bounds the pause by sharing each step with decode work._

### Overlapped scheduling

Every decode step also needs CPU work: choose the next batch, update request metadata, and launch GPU kernels. If the GPU waits for that planning each step, the gap appears as bubbles between steps. <abbr title="Planning step n+1 on the CPU while the GPU executes step n.">Overlapped scheduling</abbr> prepares step n+1 on the CPU while the GPU executes step n, so the next batch is queued before the GPU goes idle. It helps most when scheduling and <abbr title="CPU and driver time spent preparing and submitting GPU work.">launch overhead</abbr> is large relative to a step.

![Two CPU and GPU timelines. Top: serial scheduling alternates planning and execution, leaving four idle gaps on the GPU before four back-to-back GPU steps. Bottom: planning for the next step overlaps the previous GPU step, so the four GPU steps run back to back with no gaps.](/images/batching/overlapped-scheduling.svg)

_Figure 5. Schematic: serial scheduling leaves the GPU idle between steps; overlapped scheduling hides CPU planning behind the current GPU step._

> [!NOTE] Origins
> The [Orca paper](https://www.usenix.org/conference/osdi22/presentation/yu) introduced this design. SGLang builds on it with prefix caching and CUDA graphs; the benchmark above uses SGLang.

## Limits

- **KV memory, not compute, binds first here.** A 16 GB T4 runs out of KV-cache budget before a 0.6B model saturates compute. Larger models on larger GPUs hit compute sooner.
- **Prefill-heavy traffic behaves differently.** Long prompts are compute-bound; chunking or prefill/decode disaggregation matters more than a bigger batch.
- **One T4, one model.** The T4 is <abbr title="NVIDIA compute capability for Volta and Turing GPUs; it has no bfloat16 support and no FlashAttention.">sm_75</abbr>, so transfer the shape of these results, not their absolute numbers.

## Reproduce it

Start with the [simulation notebook](https://colab.research.google.com/github/ming6ao/ming6ao.github.io/blob/main/notebooks/continuous-batching-t4.ipynb) to see the roofline and scheduler simulation on a CPU in seconds. Then open the [benchmark notebook](https://colab.research.google.com/github/ming6ao/ming6ao.github.io/blob/main/notebooks/continuous-batching-t4-benchmark.ipynb) on a T4 to reproduce the measured plot. Both links are also at the top of this post, and both notebooks are self-contained.

_Figure 1 reports measured results from the benchmark notebook on one T4. Figure 2 is simulation output from the simulation notebook; Figures 3–5 are schematics._
