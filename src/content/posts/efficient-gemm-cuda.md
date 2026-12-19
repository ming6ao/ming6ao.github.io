---
title: "How Efficient GEMMs Are Actually Built: Tiling, Pipelines, and Tensor Cores"
author: Ming Gao
pubDatetime: 2026-12-15T18:30:00-08:00
status: published
tags:
  - cuda
  - gpu
  - gemm
  - cutlass
  - performance
description: "A visual guide to efficient GEMM kernels: reuse data with tiles, fuse the epilogue, keep a pipeline full, and see why Tensor Cores make data movement the hard part."
---

A matrix multiply is three loops. A fast GPU matrix multiply is mostly a data-movement problem: **where will each loaded value be reused, and what is the machine doing while the next value is in flight?**

The math is fixed:

$$
C_{ij} = \alpha \sum_{k=0}^{K-1} A_{ik} B_{kj} + \beta C_{ij},
$$

where $A$ is $M \times K$, $B$ is $K \times N$, and $C$ is $M \times N$. The direct implementation performs $2MNK$ FLOPs. What separates it from a library GEMM is how often it reloads data and how well it overlaps loading, computing, and storing.

> [!REFERENCE] Background
> The [2017 CUTLASS blog post](https://developer.nvidia.com/blog/cutlass-linear-algebra-cuda/) introduced the tile hierarchy. [Efficient GEMM in CUDA](https://github.com/NVIDIA/cutlass/blob/main/media/docs/cpp/efficient_gemm.md) describes the asynchronous machinery on later GPUs.

You can explore the same ideas in a CPU-only companion notebook:

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ming6ao/ming6ao.github.io/blob/main/notebooks/tiny_async_gemm/tiny_async_gemm_colab.ipynb)

The notebook is a **model, not an emulator**: it schedules abstract loads, matrix-multiply jobs, and stores without running CUDA. That is enough to see barriers, buffer ownership, and queues interact. Real kernel performance still has to be measured on a GPU.

## Start with reuse, not FLOPs

For an $N \times N$ product, FLOPs grow as $O(N^3)$ while the inputs and output have only $O(N^2)$ values. A simple three-loop kernel does not reuse them: it reloads rows of $A$ and columns of $B$ for every output. Once the working set outgrows the cache, those reloads reach memory.

The roofline model gives the limit. A kernel does $F$ FLOPs and moves $B$ bytes. The GPU can do at most $P$ FLOP/s and move at most $W$ bytes/s.

1. Compute alone needs at least $F/P$ seconds.
2. Data movement alone needs at least $B/W$ seconds.
3. The two limits overlap, so the run takes at least $\max(F/P,\; B/W)$ seconds.
4. Throughput is work divided by time, so it is at most

$$
\frac{F}{\max(F/P,\; B/W)} = \min(P,\; W \cdot F/B).
$$

Define arithmetic intensity as $I = F/B$, the FLOPs per byte. Then the bound is $\min(P,\; W I)$. The two limits meet when $W I = P$, or $I = P/W$. This ratio is the **balance point**. Below it, $W I < P$, so memory traffic is the limit. Above it, $W I > P$, so arithmetic is the limit.

On a T4, about 8.1 TFLOP/s of FP32 throughput and 320 GB/s of memory bandwidth put the balance point near 25 FLOPs per byte. FP16 Tensor Cores raise compute to roughly 65 TFLOP/s, moving the balance point near 200 FLOPs per byte. Hopper pushes it higher still, close to 300.

> [!DEFINITION] Performance terms
> GEMM means general matrix multiply. A FLOP is one floating-point operation. Arithmetic intensity is FLOPs divided by bytes moved. The roofline model bounds throughput by memory bandwidth and compute peak. A CUDA core is a scalar GPU arithmetic unit. Each lane performs one floating-point or integer operation at a time. A Tensor Core is a matrix GPU unit. It multiplies small matrices in one operation. FP16 and FP32 are 16-bit and 32-bit floating-point formats. TF32 is a reduced-precision Tensor Core format.

Tiling is how a kernel climbs above that line. A CTA computes a $B_{\mathrm{M}} \times B_{\mathrm{N}}$ output tile and steps through the reduction dimension $K$ in slices of width $B_{\mathrm{K}}$. One slice loads $B_{\mathrm{M}} B_{\mathrm{K}} + B_{\mathrm{K}} B_{\mathrm{N}}$ elements and performs $2 B_{\mathrm{M}} B_{\mathrm{N}} B_{\mathrm{K}}$ FLOPs. Each loaded element therefore supports

$$
\frac{2 B_{\mathrm{M}} B_{\mathrm{N}}}{B_{\mathrm{M}} + B_{\mathrm{N}}}
$$

FLOPs. A $64 \times 64$ tile gets 64 FLOPs per loaded element. A $128 \times 128$ tile gets 128. Larger tiles fetch less, but they use more shared memory, leave fewer CTAs to fill the GPU, and waste more work on edge tiles. Neighboring CTAs can also share panels through L2, so tile size and launch order both matter.

> [!DEFINITION] Tile terms
> A CTA is a cooperative thread array, also called a thread block. $B_{\mathrm{M}}$ and $B_{\mathrm{N}}$ are the output tile dimensions. $B_{\mathrm{K}}$ is the slice width along the reduction dimension $K$. Shared memory is fast on-chip storage that a CTA shares. L2 is the second-level GPU cache shared across the GPU.

> [!EXPLANATION] Why $B_{\mathrm{K}}$ cancels
> One slice loads $B_{\mathrm{K}} (B_{\mathrm{M}} + B_{\mathrm{N}})$ elements and performs $2 B_{\mathrm{M}} B_{\mathrm{N}} B_{\mathrm{K}}$ FLOPs. The factor $B_{\mathrm{K}}$ cancels from the ratio.

> [!NOTE]
> [Lab 0 in the companion notebook](https://colab.research.google.com/github/ming6ao/ming6ao.github.io/blob/main/notebooks/tiny_async_gemm/tiny_async_gemm_colab.ipynb) works through tile reuse and the extra traffic of a separate epilogue before any scheduling begins.

## The reuse ladder: CTA, warp, thread

Efficient GEMM reuses data at every level of a small hierarchy. Figure 1 shows the path for one $k$-slice and how the tiles nest.

> [!DEFINITION] Warp and thread
> A warp is a group of 32 threads that execute one instruction together. A thread is one lane of work. A CTA contains one or more warps. Registers are the fastest per-thread storage on a GPU.

![Data moves from global memory to shared memory to registers and then to CUDA or Tensor Cores. The output tile stays in registers for the whole K loop, and the epilogue stages it back through shared memory before coalesced stores.](/images/gemm/reuse-ladder.svg)

_Figure 1. The GEMM hierarchy in one picture. A CTA tile is divided into warp tiles, and each warp divides its tile into thread or matrix-unit microtiles. The full C tile stays in registers during the mainloop._

- **CTA tile.** Each CTA owns a $B_{\mathrm{M}} \times B_{\mathrm{N}}$ region of $C$ and accumulates it in registers across all of $K$. Each step fetches an $A$ panel and a $B$ panel into shared memory, where every warp can reuse them. Larger tiles reduce global fetches per FLOP, at the cost of shared memory, fewer independent CTAs, and more edge work.
- **Warp tile.** Warps split the CTA's output tile into non-overlapping pieces. Each warp loads fragments of $A$ and $B$ from shared memory into registers and computes its piece. Shared memory is banked, so the layout must keep fragment loads conflict-free; a good tile size alone is not enough.
- **Thread microtile.** Threads cannot read one another's registers, so the lowest level of reuse happens inside a thread or a cooperative matrix instruction. On CUDA cores, a thread holds a small $r_m \times r_n$ accumulator and repeatedly computes an outer product from an $A$ vector and a $B$ vector. On Tensor Cores, a warp or warp group performs a cooperative matrix multiply over distributed fragments. Either way, a loaded register value feeds several multiply-adds.

![An 8 by 1 fragment from A combines with a 1 by 8 fragment from B to produce an 8 by 8 tile of 64 accumulators. Sixteen loads support 128 FLOPs, eight FLOPs per loaded value.](/images/gemm/thread-microtile.svg)

_Figure 2. An $8 \times 8$ thread microtile. One $A$ value is reused across eight outputs and one $B$ value across eight, turning 16 loaded register values into 128 FLOPs. The 64 accumulators alone occupy 64 registers._

Figure 2 shows the trade-off. An $8 \times 8$ microtile turns 16 loaded values into 64 multiply-adds, or 8 FLOPs per loaded value. It also needs 64 registers just for accumulators, before operands, addresses, and prefetch buffers. That is why efficient GEMM kernels often have low occupancy: they spend their registers on reuse.

> [!DEFINITION] Occupancy and SM
> Occupancy is the number of resident warps or CTAs on each streaming multiprocessor. A streaming multiprocessor (SM) is one independent compute block on a GPU.

The same idea repeats at warp and CTA level with larger tiles, because shared memory and L2 are larger and slower than the register file and the caches closer to the cores.

## The epilogue is part of the kernel

> [!DEFINITION] Epilogue
> The epilogue is the code after the mainloop that writes accumulators to memory and applies final operations such as scaling, bias, or activation.

When the $K$ loop ends, $C$ sits in registers in a layout chosen for matrix multiplication. That layout is usually bad for memory stores: adjacent lanes may not own adjacent columns, so direct stores are uncoalesced. The epilogue fixes this by writing accumulator fragments to shared memory and reading them back so consecutive lanes write consecutive global addresses.

The epilogue is also the right place for everything after the sum: multiply by $\alpha$, combine with $\beta C$, add bias, clamp, or apply an activation. Fusing these operations avoids another kernel and another round trip through memory. For an $8192 \times 8192$ FP32 matrix, a separate bias-plus-activation pass reads and writes 512 MiB that a fused epilogue avoids. Bias itself is tiny in comparison and usually stays cached.

Fusion is still a trade-off. Extra epilogue work can consume registers or shared memory and lower occupancy for the whole kernel. If the GEMM is strongly compute-bound, removing a small memory-bound tail may barely matter. Fuse when the saved traffic or launch cost matters more than the pressure on the mainloop.

## Keep the pipeline full

> [!DEFINITION] Mainloop and ring buffer
> The mainloop is the repeated loop over $K$ that accumulates the output tile. A ring buffer uses several shared-memory stages to overlap loads with compute. WMMA is the warp-level matrix-multiply API.

A GEMM mainloop is deliberately register-heavy. Accumulators and fragment buffers claim much of the register file, and shared-memory stages limit how many CTAs fit on an SM. A fast GEMM therefore often has few resident warps. It does not hide latency by switching among many warps; it overlaps stages of its own loop.

While compute multiplies stage $s$, copies fill stage $s+1$ from global memory. At the register level, while a warp multiplies one group of fragments, the next group can be arriving from shared memory. Figure 3 compares a synchronous loop with this pipelined version.

![Two schedules compared. In the synchronous schedule each load includes a bus transfer and a latency tail, and compute waits after every load. In the pipelined ring buffer, several loads are outstanding together, compute runs continuously after the first tile arrives, and the producer later reloads stages as compute frees them.](/images/gemm/pipeline-timeline.svg)

_Figure 3. The same mainloop with and without a ring buffer. Pipelining does not make a transfer faster; it puts transfers and compute on the same timeline. This is a schematic in abstract time, not a hardware measurement._

A buffer can be reused safely only when two things are true: **the new tile has arrived** and **the previous tile has been consumed**. A ring buffer therefore gives every stage a `full` barrier and an `empty` barrier. The producer waits for empty before filling a stage; the consumer waits for full before reading it. More stages cover more load latency, but each stage costs shared memory and must be kept consistent.

> [!TIP]
> A producer waiting for an empty buffer while compute is saturated is healthy backpressure, not a problem. More stages only help while the consumer is waiting for data.

The copy mechanism has changed across GPU generations:

- On Volta and Turing, including the T4, ordinary loads copy data into shared memory. A double buffer overlaps those loads with math, but the computing warps still issue them.
- Ampere added `cp.async`, which copies global data directly into shared memory asynchronously. A warp commits copies in groups and waits until all but the newest $N$ groups are done. This removes the copy from the register path, but the same warps still spend issue slots starting future copies.
- Hopper added the Tensor Memory Accelerator (TMA). One thread issues a bulk tile copy described by a tensor map, and TMA fills shared memory without per-element loads from consumer warps. A transaction barrier tracks completion: the producer announces how many units to expect, TMA supplies them as data lands, and the consumer waits for that stage to become full.

The [companion notebook](https://colab.research.google.com/github/ming6ao/ming6ao.github.io/blob/main/notebooks/tiny_async_gemm/tiny_async_gemm_colab.ipynb) builds this ring. Its first labs show load latency and how stages hide it. Its fault lab then breaks the protocol: releasing a buffer before compute finishes is caught as a hazard, forgetting to release it deadlocks the producer, and reusing a stale barrier generation makes a wait return too early.

Tensor Core work is asynchronous too. On Hopper, warpgroup matrix-multiply instructions (WGMMA) are committed in groups and awaited later. Waiting for every group forces the consumer to stop, then spend issue time starting the next operation. Allowing one more group in flight lets the next job queue behind the current one. In the companion model, raising the pending-compute cap from one group to two raises compute utilization from 70.7% to 77.3%. Extra depth reduces how long the consumer waits but no longer changes makespan once compute is saturated.

None of TMA, transaction barriers, or WGMMA exists on a T4. T4 kernels use ordinary loads, `__syncthreads()`, warp-level `mma` or WMMA operations, and instruction scheduling. The protocol questions still apply: who may touch a buffer, which wait can be delayed, and what happens when a queue fills.

## Fit the grid to the matrix

Inside the mainloop, tile sizes control reuse. Around it, launch shape and work assignment decide whether the SMs stay busy. Figure 4 shows three grid-level levers.

![Three grid-level scheduling ideas: an extra output tile creates a mostly idle second wave; grouping the first four launched CTAs into a two-by-two block lets them share both A and B panels; splitting the reduction across K produces partial results that a second kernel combines into C.](/images/gemm/grid-mapping.svg)

_Figure 4. Three grid-level levers: avoid a nearly empty final wave, group launched CTAs so both panels stay hot in L2, and split a long K when the output has too few tiles. Split-K's partials cost workspace and a second reduction._

- **Tile shape and waves.** A grid runs in waves, limited by how many CTAs fit on each SM. A nearly empty last wave wastes most of the GPU, while an oversized tile wastes work on the edges of a small or skewed matrix. Tile shape has to fit both the machine and the problem.
- **Launch order and L2.** A grouped launch sends concurrent CTAs to a compact block of output tiles, so they reuse both $A$ and $B$ panels while those panels are in L2. CUTLASS calls this CTA rasterization. It changes no arithmetic, only which CTAs run near each other in time.
- **Split-K and sliced-K.** When $M$ and $N$ are small and $K$ is long, the grid has too few output tiles. Split-K cuts the reduction across CTAs and combines their partials in a second kernel: more parallelism, but workspace, extra traffic, and a changed summation order. Sliced-K splits $K$ among warps inside one CTA instead. It avoids the extra kernel and workspace, but does not create more CTAs.
- **Persistent CTAs.** A normal launch pays startup, pipeline fill, and drain for every CTA. A persistent kernel launches only enough CTAs to fill the SMs, and each loops over output tiles from a scheduler. Startup is paid once, and the producer can begin loading the next tile while the consumer finishes the current epilogue. In the companion's eight-tile preset, persistence saves about 16% of abstract makespan.

## Tensor Cores move the bottleneck inward

The 2017 blog introduced Tensor Cores with a $4 \times 4 \times 4$ matrix multiply-accumulate: FP16 inputs, FP16 or FP32 accumulators, and a warp-level WMMA API with a $16 \times 16 \times 16$ warp tile underneath. Instruction shapes and warp organization have changed since then, but the hierarchy has not.

What changes is the balance point. Tensor Cores raise compute throughput while memory bandwidth stays roughly fixed, so the same tile no longer supplies enough arithmetic per byte. More of the kernel's complexity moves into keeping the Tensor Cores fed: larger tiles, L2-aware launch order, asynchronous copies, and extra warps whose only job is to move data.

The T4 is a useful boundary here. It can show the tiling hierarchy, epilogue fusion, L2 ordering, split-K, and persistent scheduling. It also has warp-level Tensor Cores, so it can compare FP32 CUDA-core GEMM with FP16 Tensor Core GEMM through a library. What it cannot run is the later asynchronous machinery.

| Technique or mechanism                                              | T4 (compute capability 7.5)                   | First common generation                               |
| ------------------------------------------------------------------- | --------------------------------------------- | ----------------------------------------------------- |
| Tiling, register blocking, fused epilogue, split-K, persistent CTAs | Yes                                           | Portable strategies; scheduling is not an ISA feature |
| Warp-level Tensor Cores                                             | Yes, for FP16 and low-precision integer paths | Volta and Turing                                      |
| TF32 and BF16 Tensor Core math                                      | No                                            | Ampere                                                |
| `cp.async` asynchronous global-to-shared copies                     | No                                            | Ampere                                                |
| TMA bulk copies with transaction barriers, and WGMMA                | No                                            | Hopper                                                |
| Thread-block clusters, multicast TMA, Blackwell `tcgen05`           | No                                            | Hopper and Blackwell                                  |

On Hopper, CUTLASS splits a CTA's warps into roles, shown in Figure 5. A **producer warp group** waits for an empty stage and issues TMA copies. A **consumer warp group** waits for full stages, issues Tensor Core work, and releases each stage when compute no longer reads it. The producer mostly handles addresses and barriers, so it needs few of the accumulator registers. The consumer's job is to keep the Tensor Cores issuing. Each role runs at its own pace while the ring buffer absorbs the difference.

![A producer warp group issues TMA copies into stages of a shared-memory ring. A consumer warp group waits for full stages, issues asynchronous MMA groups, runs the epilogue, and signals empty barriers so the producer can reuse slots.](/images/gemm/warp-specialized.svg)

_Figure 5. Warp specialization on Hopper, simplified. The producer waits on empty stages, TMA fills them and completes the full barriers, and the consumer waits on full stages and releases them after compute. The epilogue runs after the MMA groups finish._

Hopper CUTLASS uses this idea in three related shapes. The basic kernel has one producer group and one consumer group per CTA. The persistent cooperative variant keeps CTAs resident and splits one large output tile between two consumer groups, so each group needs fewer accumulators. The ping-pong variant gives the two consumer groups different output tiles, letting one group's epilogue overlap the other's matrix multiplication. In the companion's ping-pong lab, two independent streams sharing the compute and epilogue engines cut abstract makespan from 5,857 to 4,633 ticks and raise compute utilization from 69.9% to 88.4%; a longer epilogue widens the gap.

> [!CAUTION]
> Hopper's warp-specialization scheme is not a universal recipe. The CUTLASS document notes that Blackwell uses a substantially different structure while keeping the producer-consumer idea. Role separation and explicit buffer ownership transfer; the number of warpgroups, instruction types, and barriers do not.

## Measure, then change one thing

The model is good for reasoning about queues and barriers. Performance claims still need a GPU, a correctness test, and a fair baseline.

**Verify before timing.** Compare against a reference GEMM on random inputs and on dimensions that are not multiples of any tile size. Exercise $\alpha$ and $\beta$, row-major and column-major layouts, and fused epilogue paths. If precision changes, measure accuracy as well as speed: an FP16 Tensor Core result is not expected to match FP32 bit for bit.

**Measure the same work.** Warm up, time with CUDA events, and synchronize so the host clock does not measure an unfinished launch. Report medians and multiple sizes. Count $2MNK$ FLOPs and compare against both an empirical ceiling and a library baseline. Keep precision and layout matched. On Ampere and newer, disable TF32 when making an FP32 comparison, since TF32 is a different math mode with different precision and throughput.

**Use symptoms to pick the next experiment.** Change one thing at a time so each change tests a specific hypothesis.

| Symptom                                                | Likely cause                                                       | Try                                                             |
| ------------------------------------------------------ | ------------------------------------------------------------------ | --------------------------------------------------------------- |
| Compute is idle and DRAM traffic per FLOP is high      | CTA tile too small, poor L2 sharing, or uncoalesced loads          | Larger tile, better shared-memory layout, swizzled launch order |
| Compute has gaps that match load waits                 | Not enough stages, synchronous copies, or too much copy-issue work | Deeper ring, `cp.async`, TMA or producer warps where available  |
| Compute idles briefly between Tensor Core operations   | Consumer waits after every async group                             | Allow bounded in-flight MMA groups and delay the wait           |
| One long tail wave or a few straggler CTAs             | Wave quantization, mismatched tile shape, or work imbalance        | Better tile shape, split-K or sliced-K, persistent scheduling   |
| A separate epilogue pass is a visible fraction of time | Unfused elementwise work                                           | Fuse cheap operations; check the register and occupancy cost    |

Most projects should start with a library. cuBLAS and cuBLASLt are tuned for standard shapes, and CUTLASS lets a project customize the pieces when it needs a fused epilogue, an unusual layout, or a schedule for fixed shapes. A hand-written GEMM that merely ties a vendor kernel is a learning exercise. One that wins usually knows something the library does not: the shapes are fixed, the next operation can be fused, or a particular cost can be moved off the critical path.

The short version is the whole design. **Tiles decide where each byte is reused. Pipelines decide whether compute waits for the next byte. The grid decides whether enough CTAs are doing useful work. Tensor Cores raise the compute ceiling until those three questions dominate.** Instruction names and tile sizes change with each GPU generation; that structure has survived several of them.

## Sources and further reading

- [Efficient GEMM in CUDA](https://github.com/NVIDIA/cutlass/blob/main/media/docs/cpp/efficient_gemm.md) — the CUTLASS design document: hierarchy, epilogue, pipelining, rasterization, split-K, and Hopper kernels.
- [CUTLASS: Fast Linear Algebra in CUDA C++](https://developer.nvidia.com/blog/cutlass-linear-algebra-cuda/) — the 2017 introduction by Andrew Kerr, Duane Merrill, Julien Demouth, and John Tran.
- [The Tiny Async GEMM Machine](https://colab.research.google.com/github/ming6ao/ming6ao.github.io/blob/main/notebooks/tiny_async_gemm/tiny_async_gemm_colab.ipynb) — the CPU-only companion notebook. See the [README and simulator source](https://github.com/ming6ao/ming6ao.github.io/tree/main/notebooks/tiny_async_gemm) in the repository.
