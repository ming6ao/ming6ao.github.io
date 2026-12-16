---
title: "How Efficient GEMMs Are Actually Built: Tiling, Pipelines, and Tensor Cores from First Principles"
author: Ming Gao
pubDatetime: 2026-12-15T18:30:00-08:00
status: published
tags:
  - cuda
  - gpu
  - gemm
  - cutlass
  - performance
description: "A visual guide to efficient GEMM kernels: reuse tiles, fuse the epilogue, keep a pipeline full, and understand why Tensor Cores make feeding the math units the hard part."
---

A matrix multiply is three loops. A fast matrix multiply on a GPU is mostly a data-movement design: **where will each loaded value be reused, and what is the machine doing while the next value is in flight?**

The algebra is fixed. We want

$$
C_{ij} = \alpha \sum_{k=0}^{K-1} A_{ik} B_{kj} + \beta C_{ij},
$$

where $A$ is $M \times K$, $B$ is $K \times N$, and $C$ is $M \times N$. The direct implementation performs $2MNK$ FLOPs. What separates it from a library GEMM is how often it reloads data and how well it overlaps loading, computing, and storing.

Two NVIDIA sources describe the design. The [2017 CUTLASS blog post](https://developer.nvidia.com/blog/cutlass-linear-algebra-cuda/) introduced the tile hierarchy for Volta. The current [Efficient GEMM in CUDA](https://github.com/NVIDIA/cutlass/blob/main/media/docs/cpp/efficient_gemm.md) document adds the asynchronous machinery used on later GPUs, and notes that Hopper's design does not carry over unchanged to Blackwell. This post builds the durable mental model from both.

You can explore the ideas in a CPU-only companion notebook, on either a CPU runtime or a T4-backed Colab runtime:

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ming6ao/ming6ao.github.io/blob/main/notebooks/tiny_async_gemm/tiny_async_gemm_colab.ipynb)

The notebook is a **model, not an emulator**: it schedules abstract loads, matrix-multiply jobs, and stores without executing CUDA. That is enough to see barriers, buffer ownership, and queues interact. Real kernel performance still has to be measured on a GPU.

## Start with bytes, not FLOPs

For a large square product, FLOPs grow as $O(N^3)$ while the inputs and output have only $O(N^2)$ elements. If each element were fetched from DRAM once, arithmetic intensity would grow as $O(N)$ FLOPs per byte. A simple three-loop kernel does not get that reuse: it reloads rows of $A$ and columns of $B$ for every output, and once the working set outgrows the cache, those reloads reach memory.

The roofline model captures the trade-off. If a kernel performs $F$ FLOPs, moves $B$ bytes, has access to $P$ FLOP/s, and memory delivers $W$ bytes/s, then its attainable throughput is bounded by

$$
\min(P,\; W \cdot F/B).
$$

The ratio $P/W$ is the **balance point**. Below it, moving bytes is the limit; above it, doing arithmetic is. The T4 illustrates why Tensor Cores change the problem: roughly 8.1 TFLOP/s in FP32 against 320 GB/s puts the balance point near 25 FLOPs per byte, while about 65 TFLOP/s of FP16 Tensor Core throughput moves it near 200. A Hopper Tensor Core is higher still, close to 300.

Tiling is how a kernel climbs above that line. A CTA (thread block) computes a $B_M \times B_N$ output tile and steps through $K$ in slices of width $B_K$. One slice loads $B_M B_K + B_K B_N$ elements and performs $2 B_M B_N B_K$ FLOPs, so each loaded element supports

$$
\frac{2 B_M B_N}{B_M + B_N}
$$

FLOPs. A $64 \times 64$ CTA tile gets 64 FLOPs per loaded element; a $128 \times 128$ tile gets 128. Bigger tiles fetch less, but use more shared memory, create fewer CTAs, and waste more work on edge tiles. There is no free corner of the design space.

Those numbers describe the load boundary between global memory and the CTA. Neighboring CTAs can share the same panels through L2, so the effective DRAM traffic can be lower. That is why tile size and launch order both matter.

> [!NOTE]
> [Lab 0 in the companion](https://colab.research.google.com/github/ming6ao/ming6ao.github.io/blob/main/notebooks/tiny_async_gemm/tiny_async_gemm_colab.ipynb) works through tile reuse and the extra traffic of a separate epilogue before any scheduling begins.

## The reuse ladder: CTA, warp, thread

Efficient GEMM moves data through a small hierarchy, reusing it at every step. Figure 1 shows the path for one $k$-slice and the nesting of tiles.

![Data moves from global memory to shared memory to registers and then to CUDA or Tensor Cores. The output tile stays in registers for the whole K loop, and the epilogue stages it back through shared memory before coalesced stores.](/images/gemm/reuse-ladder.svg)

_Figure 1. The GEMM hierarchy in one picture. A CTA tile is partitioned into warp tiles, and each warp partitions its tile into thread or matrix-unit microtiles. The full C tile stays in registers during the mainloop._

**CTA tile.** Each CTA owns a $B_M \times B_N$ region of $C$ and accumulates it in registers across all of $K$. For each step it fetches an $A$ panel and a $B$ panel into shared memory, where every warp can reuse them. Larger CTA tiles reduce global fetches per FLOP. The cost is more shared memory, fewer independent CTAs for the GPU, and more out-of-bounds work on matrices that do not divide evenly.

**Warp tile.** Warps divide the CTA's output tile into non-overlapping pieces. Each warp loads fragments of $A$ and $B$ from shared memory into registers and computes its piece. Shared memory is fast, but it is banked: if lanes access addresses in the same bank, the accesses serialize. A warp tile must therefore come with layouts that keep fragment loads conflict-free, not just with a tile size.

**Thread microtile.** Threads cannot read one another's registers, so reuse at the bottom must happen inside a thread or inside one cooperative matrix instruction. On CUDA cores, a thread holds a small $r_m \times r_n$ accumulator microtile and repeatedly computes an outer product from an $A$ vector and a $B$ vector. On Tensor Cores, a warp or warp group performs a cooperative matrix multiply over distributed fragments. Either way, a value loaded into a register is used for several multiply-adds.

![An 8 by 1 fragment from A combines with a 1 by 8 fragment from B to produce an 8 by 8 tile of 64 accumulators. Sixteen loads support 128 FLOPs, eight FLOPs per loaded value.](/images/gemm/thread-microtile.svg)

_Figure 2. An $8 \times 8$ thread microtile. One $A$ value is reused across eight outputs and one $B$ value across eight, turning 16 loaded register values into 128 FLOPs. The 64 accumulators alone occupy 64 registers._

Figure 2 makes the trade-off concrete. An $8 \times 8$ microtile turns 16 loaded values into 64 multiply-adds, or 8 FLOPs per loaded value. It also needs 64 registers just for the accumulators, before operand fragments, addresses, and prefetch buffers. That is why efficient GEMM kernels often have low occupancy: they spend their register budget on reuse.

The same idea repeats at the warp level, and then at the CTA level, with larger tiles because shared memory and L2 are slower and larger than the register file and caches closer to the cores.

## The epilogue is part of the kernel

When the $K$ loop ends, $C$ is in registers in a layout chosen for matrix multiplication. That layout is usually poor for writing memory: adjacent lanes may not own adjacent columns, so direct stores are uncoalesced. The epilogue rearranges the result. Threads write accumulator fragments into shared memory, then read them back so consecutive lanes write consecutive global addresses.

The epilogue is also the right place to do everything after the sum: multiply by $\alpha$, combine with $\beta C$, add bias, clamp, or apply an activation. Fusing those operations avoids another kernel and another round trip through memory. For an $8192 \times 8192$ FP32 matrix, a separate bias-plus-activation pass reads and writes 512 MiB that a fused epilogue need not move. Bias itself is tiny in comparison and usually stays cached.

Fusion is still a trade-off. Extra epilogue work can consume registers or shared memory and lower occupancy for the whole kernel. If the GEMM is strongly compute-bound, removing a small memory-bound tail may change little. Fuse when the saved traffic or launch matters more than the extra pressure on the mainloop.

## Keep the pipeline full

A GEMM mainloop is deliberately register-heavy. Accumulators and fragment buffers claim much of the register file, and shared-memory stages limit how many CTAs fit on an SM. A fast GEMM therefore often has few resident warps. It does not try to hide all latency by switching between many warps; it overlaps stages of its own loop.

While compute multiplies stage $s$, copies fill stage $s+1$ from global memory. At the register level, while a warp multiplies one group of fragments, the next group can be arriving from shared memory. Figure 3 contrasts a synchronous loop with this pipelined version.

![Two schedules compared. In the synchronous schedule each load includes a bus transfer and a latency tail, and compute waits after every load. In the pipelined ring buffer, several loads are outstanding together, compute runs continuously after the first tile arrives, and the producer later reloads stages as compute frees them.](/images/gemm/pipeline-timeline.svg)

_Figure 3. The same mainloop with and without a ring buffer. Pipelining does not make a transfer faster; it puts transfers and compute on the same timeline. This is a schematic in abstract time, not a hardware measurement._

A buffer needs two facts before it can be reused safely: **the new tile has arrived**, and **the previous tile has been consumed**. A ring buffer therefore has a `full` barrier and an `empty` barrier for every stage. The producer waits for empty before filling a stage; the consumer waits for full before reading it. More stages cover more load latency, but each stage costs shared memory and adds another buffer that must be kept consistent.

> [!TIP]
> A producer that waits for an empty buffer while compute is saturated is healthy backpressure, not a problem. More stages only help while the consumer is waiting for data.

The mechanism that moves data has changed across generations:

- On Volta and Turing, including the T4, ordinary loads copy data into shared memory. A double buffer lets those loads overlap with math, but the computing warps still issue them and hold any in-flight data.
- Ampere added `cp.async`, which copies global data directly into shared memory asynchronously. A warp commits copies in groups and waits until all but the newest $N$ groups are done. This removes the copy from the register path, but the same warps still spend issue slots starting future copies.
- Hopper added the Tensor Memory Accelerator, or TMA. One thread issues a bulk tile copy described by a tensor map, and TMA fills shared memory without per-element loads from consumer warps. A transaction barrier tracks completion: the producer announces how many units to expect, TMA supplies them as data lands, and the consumer waits for that stage to become full.

The [companion notebook](https://colab.research.google.com/github/ming6ao/ming6ao.github.io/blob/main/notebooks/tiny_async_gemm/tiny_async_gemm_colab.ipynb) builds exactly this ring. Its first labs expose load latency and show stages hiding it until compute stays busy. Its fault lab then breaks the protocol: releasing a buffer before compute finishes is caught as a hazard, forgetting to release it deadlocks the producer, and reusing a stale barrier generation makes a wait return before the new tile is ready.

Tensor Core work is asynchronous too. On Hopper, warpgroup matrix-multiply instructions (WGMMA) are committed in groups and awaited later. Waiting for every group immediately forces the consumer to wait, then spend issue time starting the next operation. Allowing one more group in flight lets the next job queue behind the current one. In the companion model, raising the pending-compute cap from one group to two cuts an eight-stage run from 1,449 to 1,325 abstract ticks and raises compute utilization from 70.7% to 77.3%. Extra depth beyond that reduces how long the consumer waits, but no longer changes makespan because the compute engine is already saturated.

None of TMA, transaction barriers, or WGMMA exists on a T4. T4 kernels use ordinary loads, `__syncthreads()`, warp-level `mma` or WMMA operations, and instruction scheduling. The model is useful precisely because those protocol questions—who may touch which buffer, which wait can be delayed, what happens when the queue fills—stay the same even when the instructions differ.

## Fit the grid to the matrix

Inside the mainloop, tile sizes control reuse. Around it, launch shape and work assignment decide whether the SMs are actually busy. Figure 5 shows three of the main grid-level levers.

![Three grid-level scheduling ideas: an extra output tile creates a mostly idle second wave; grouping the first four launched CTAs into a two-by-two block lets them share both A and B panels; splitting the reduction across K produces partial results that a second kernel combines into C.](/images/gemm/grid-mapping.svg)

_Figure 5. Three grid-level levers: avoid a nearly empty final wave, group launched CTAs so both panels stay hot in L2, and split a long K when the output has too few tiles. Split-K's partials cost workspace and a second reduction._

**Tile shape and waves.** A grid runs in waves, limited by how many CTAs fit on each SM. A nearly empty last wave wastes most of the GPU, while an oversized tile wastes work on the edges of a small or skewed matrix. Tile shape has to fit both the machine and the problem.

**Launch order and L2.** A grouped launch sends concurrent CTAs to a compact block of output tiles, so they reuse both $A$ and $B$ panels while those panels are in L2. CUTLASS calls this CTA rasterization. It changes no arithmetic, only which CTAs run near each other in time.

**Split-K and sliced-K.** When $M$ and $N$ are small and $K$ is long, the grid has too few output tiles. Split-K cuts the reduction across CTAs and combines their partials in a second kernel: more parallelism, but workspace, extra traffic, and a changed summation order. Sliced-K splits $K$ among warps inside one CTA instead. It avoids the extra kernel and workspace, but does not create more CTAs.

**Persistent CTAs.** A normal launch pays startup, pipeline fill, and drain for every CTA. A persistent kernel launches only enough CTAs to fill the SMs, and each loops over output tiles from a scheduler. Startup is paid once, and the producer can begin loading the next tile while the consumer finishes the current epilogue. In the companion's eight-tile preset, persistence saves about 16% of abstract makespan because none of that startup repeats.

## Tensor Cores move the bottleneck inward

The 2017 blog introduced Tensor Cores with a modest-sounding unit: a $4 \times 4 \times 4$ matrix multiply-accumulate with FP16 inputs and FP16 or FP32 accumulators. A warp used the WMMA API to operate on cooperative fragments, with a $16 \times 16 \times 16$ warp tile underneath. Today's instruction shapes, precisions, and warpgroup organization differ, and WMMA is not the fastest path on recent hardware. The hierarchy is unchanged.

What changes is the balance point. When Tensor Cores multiply compute throughput while memory bandwidth stays roughly fixed, the same tile no longer supplies enough arithmetic per byte. More of the kernel's complexity moves into keeping the Tensor Cores fed: larger tiles, L2-aware launch order, asynchronous copies, and extra warps whose only job is to keep data moving.

The T4 is a useful boundary for this story. It can demonstrate the tiling hierarchy, epilogue fusion, L2 ordering, split-K, and persistent scheduling. It also has warp-level Tensor Cores, so it can compare FP32 CUDA-core GEMM with FP16 Tensor Core GEMM through a library. What it cannot run is the later asynchronous machinery.

| Technique or mechanism                                              | T4 (compute capability 7.5)                   | First common generation                               |
| ------------------------------------------------------------------- | --------------------------------------------- | ----------------------------------------------------- |
| Tiling, register blocking, fused epilogue, split-K, persistent CTAs | Yes                                           | Portable strategies; scheduling is not an ISA feature |
| Warp-level Tensor Cores                                             | Yes, for FP16 and low-precision integer paths | Volta and Turing                                      |
| TF32 and BF16 Tensor Core math                                      | No                                            | Ampere                                                |
| `cp.async` asynchronous global-to-shared copies                     | No                                            | Ampere                                                |
| TMA bulk copies with transaction barriers, and WGMMA                | No                                            | Hopper                                                |
| Thread-block clusters, multicast TMA, Blackwell `tcgen05`           | No                                            | Hopper and Blackwell                                  |

On Hopper, the CUTLASS design splits a CTA's warps into roles, shown in Figure 4. A **producer warp group** waits for an empty stage and issues TMA copies. A **consumer warp group** waits for full stages, issues Tensor Core work, and releases each stage when compute no longer reads it. The producer's job is mostly addresses and barriers, so it needs little of the accumulator register budget. The consumer's job is to keep the Tensor Cores issuing. Each role can run at its own pace while the ring buffer absorbs the difference.

![A producer warp group issues TMA copies into stages of a shared-memory ring. A consumer warp group waits for full stages, issues asynchronous MMA groups, runs the epilogue, and signals empty barriers so the producer can reuse slots.](/images/gemm/warp-specialized.svg)

_Figure 4. Warp specialization on Hopper, simplified. The producer waits on empty stages, TMA fills them and completes the full barriers, and the consumer waits on full stages and releases them after compute. The epilogue runs after the MMA groups finish._

Hopper CUTLASS uses this idea in three related shapes. The basic kernel has one producer group and one consumer group per CTA. The persistent cooperative variant keeps CTAs resident and has two consumer groups split one large output tile between them, so each group needs fewer accumulators. The ping-pong variant gives the two consumer groups different output tiles, letting one group's epilogue overlap the other's matrix multiplication. In the companion's ping-pong lab, two independent consumer streams sharing the compute and epilogue engines cut abstract makespan from 5,857 to 4,633 ticks and raise compute utilization from 69.9% to 88.4%; a longer epilogue widens the gap.

> [!CAUTION]
> Hopper's warp-specialization scheme is not a universal recipe. The CUTLASS document notes that Blackwell uses a substantially different structure, while keeping the producer-consumer idea. Role separation and explicit buffer ownership transfer; the number of warpgroups, instruction types, and barriers do not.

## Measure, then change one thing

The model is good for reasoning about queues and barriers. Performance claims still need a GPU, a correctness test, and a fair baseline.

**Verify before timing.** Compare against a reference GEMM on random inputs and on dimensions that are not multiples of any tile size. Exercise $\alpha$ and $\beta$, row-major and column-major layouts, and fused epilogue paths. If precision changes, measure accuracy as well as speed: an FP16 Tensor Core result is not expected to match FP32 bit for bit.

**Measure the same work.** Warm up, time with CUDA events, and synchronize so the host clock does not measure an unfinished launch. Report medians and multiple sizes. Count $2MNK$ FLOPs and compare against both an empirical ceiling and a library baseline. Keep precision and layout matched. On Ampere and newer, disable TF32 when making an FP32 comparison, since TF32 is a different math mode with different precision and throughput.

**Use symptoms to choose the next experiment.** One change at a time is enough if each change tests a specific hypothesis.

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

- [Efficient GEMM in CUDA](https://github.com/NVIDIA/cutlass/blob/main/media/docs/cpp/efficient_gemm.md) — the current CUTLASS design document: hierarchy, epilogue, pipelining, rasterization, split-K and sliced-K, and Hopper kernel designs.
- [CUTLASS: Fast Linear Algebra in CUDA C++](https://developer.nvidia.com/blog/cutlass-linear-algebra-cuda/) — the 2017 introduction by Andrew Kerr, Duane Merrill, Julien Demouth, and John Tran for the original hierarchical formulation and Volta context.
- [The Tiny Async GEMM Machine](https://colab.research.google.com/github/ming6ao/ming6ao.github.io/blob/main/notebooks/tiny_async_gemm/tiny_async_gemm_colab.ipynb) — the CPU-only companion notebook, with a [README and simulator source](https://github.com/ming6ao/ming6ao.github.io/tree/main/notebooks/tiny_async_gemm) in the repository.

_The figures are original schematics drawn for this post, based on the dataflow described in the sources above._
