# Tiny Async GEMM Machine

A deterministic, CPU-only model of the dataflow behind asynchronous GEMM
kernels. It lets you run TMA, transaction barriers, WGMMA-style commit groups,
warp specialization, ping-pong consumers, and persistent scheduling on any
laptop or on a T4-backed Colab runtime.

This is a **model, not an instruction emulator**. It answers questions such as
"which wait disappears when I add a producer?" and "how many stages are useful
for this load latency?" It does not predict timings for a particular GPU.

Companion notebook: [`tiny_async_gemm_colab.ipynb`](tiny_async_gemm_colab.ipynb).

## Quick start

The package uses only the Python standard library. Matplotlib is imported only
when you call `plot_timeline`.

```python
from tiny_async_gemm import run_scenario, sweep

result = run_scenario("warp_specialized", stages=6)
print(result.summary())

for r in sweep("warp_specialized", "stages", [1, 2, 3, 4, 5, 6, 7, 8]):
    print(r.spec.stages, r.makespan, f"{r.metrics.compute_utilization:.1%}")
```

For a timeline plot:

```python
import matplotlib.pyplot as plt
from tiny_async_gemm.visualize import plot_timeline

fig, ax = plot_timeline(run_scenario("ping_pong"))
plt.show()
```

Run the tests from this directory:

```bash
python -m unittest discover -s tests -v
```

## Fidelity contract

The simulator models **issue, completion, ordering, ownership, and overlap**:

- One shared transfer bus with pipelined latency.
- One FIFO tensor-compute engine.
- One FIFO epilogue engine.
- Agents that suspend on synchronization instead of busy-waiting.
- Shared-memory slots with explicit ownership checks.
- Transaction barriers with arrival counts, transaction counts, and monotonic
  generations.
- Ordered async groups with `wait_group(N)` ("all but the newest N groups are
  complete").
- Explicit hazard checks for overwriting full slots, reading unfinished loads,
  releasing a buffer while compute still reads it, and waiting for a generation
  that does not exist yet.

It does not model:

- PTX/SASS instructions, register allocation, warp scheduling, or real issue
  width.
- TMA tensor maps, swizzling, shared-memory bank conflicts, or L2/DRAM behavior.
- Tensor-core arithmetic or matrix shapes.
- Warp-group allocation. Ping-pong is two independent producer/consumer streams
  sharing global engines, not one producer warp explicitly serving both
  consumers.
- Cluster multicast or distributed shared memory.
- Blackwell tensor memory and `tcgen05`. Hopper-style mechanisms are the target.

All durations are abstract ticks. Use the model to compare protocols and locate
bottlenecks, not to estimate wall-clock time.

## How a run works

`run_scenario` builds a fresh simulator and three engines (load, compute, and
epilogue), starts the protocol's agents, then runs until every event is
processed. An agent is a Python generator:

```python
yield empty_barrier.wait(generation)   # suspend if the slot is not free
slot.begin_load(owner)                 # claim the slot
full_barrier.arrive_expect_tx(1)       # announce what TMA must deliver
yield Sleep(issue_ticks)
load = machine.load.submit(label)      # non-blocking engine request
load.add_done_callback(on_complete)    # TMA completion updates slot + barrier
```

When a completion updates a barrier or group, waiters whose predicate is now
true are scheduled at the current tick. The event queue is ordered by time and
insertion sequence, so repeated runs produce the same trace.

## Scenarios

| Name | Protocol | Defaults | Used to show |
|---|---|---|---|
| `synchronous` | A worker loads a tile, waits, computes, repeats | 32 k-tiles, 1 buffer | Exposed load latency and no overlap |
| `cp_async` | One worker owns a ring buffer; copy groups are committed and awaited | 32 k-tiles, 5 stages | Asynchronous loads issued by the same warps that compute |
| `warp_specialized` | One producer issues TMA; one consumer waits on transaction barriers, issues async MMA groups, and runs the epilogue | 32 k-tiles, 5 stages, max 2 pending MMA groups | Decoupled loading, barrier phases, delayed compute waits |
| `ping_pong` | Two streams share the engines; each stream has its own accumulator slot and ring | 8 tiles, 2 streams, 16 k-tiles | One stream's epilogue overlapping another stream's compute |
| `persistent` | Two streams process their assigned tiles through one ring and pay launch/prologue once | 8 tiles, 16 k-tiles, 80 launch + 60 prologue ticks | Amortized startup and cross-tile prefetch |
| `nonpersistent` | Worker launches a fresh pipeline for every tile and pays startup each time | Same as `persistent` | Startup and pipeline-fill cost repeated per tile |

`streams=1` on `ping_pong`, `persistent`, or `nonpersistent` is a useful
baseline with the same number of tiles.

Scenario overrides go directly to `run_scenario`:

```python
run_scenario("ping_pong", tiles=12, streams=2, k_tiles=24)
run_scenario("warp_specialized", max_pending_mma_groups=None)  # unbounded
```

`max_pending_mma_groups=None` allows the consumer to issue groups without an
explicit pending-group cap; ring-buffer ownership still bounds them. With a
finite value, after each commit the consumer runs `wait_group(limit - 1)`, so
at most `limit` groups are pending when it continues.

### Machine parameters

`MachineConfig` holds the abstract timings:

| Field | Meaning |
|---|---|
| `load_ticks_per_unit` | Bus time for one tile's transfer |
| `load_latency_ticks` | Delay from the end of a transfer to its completion |
| `tma_issue_ticks` | Producer time to issue one TMA transfer |
| `cp_async_issue_ticks` | Worker time to issue one copy group |
| `async_mma_issue_ticks` | Consumer time to issue one async MMA job |
| `mma_ticks` | Compute-engine time per k-tile |
| `epilogue_ticks` | Epilogue-engine time per output tile; zero skips store jobs |

```python
from tiny_async_gemm import MachineConfig, run_scenario

fast_loads = MachineConfig(load_ticks_per_unit=8, load_latency_ticks=160)
run_scenario("warp_specialized", machine=fast_loads)
```

TMA and `cp.async` share the same load bus, so a comparison changes only issue
cost and synchronization. Both MMA groups and the consumer's issue delay are
explicit, which is why serializing every group (`max_pending_mma_groups=1`)
leaves small gaps and allowing overlap removes them.

### Sweeps

`sweep` varies one scenario or machine field and returns a list of results:

```python
from tiny_async_gemm import sweep

stage_results = sweep(
    "warp_specialized", "stages", [1, 2, 3, 4, 5, 6, 7, 8]
)
epilogue_results = sweep(
    "ping_pong", "epilogue_ticks", [0, 80, 160, 240], streams=1
)
```

## Reading results

`RunResult.metrics` contains:

- `makespan`: last agent completion time.
- `tiles_computed`, `tiles_stored`: compute jobs divided by `k_tiles`, and
  epilogue jobs.
- `compute_busy`, `load_busy`, `epilogue_busy`: occupied engine ticks. Load
  busy time counts only the shared bus interval, not the latency tail.
- `compute_utilization`, `load_utilization`, `epilogue_utilization`: busy ticks
  divided by makespan.
- `first_compute_start`, `last_compute_end`: fill and drain boundaries.
- `stall_ticks`: total suspended time by category, excluding scheduler waits
  (for example a worker waiting for its own pipeline to finish).

The trace stores `Span` records for `load`, `compute`, `epilogue`, and `wait`.
A load span runs from issue to completion and also stores `bus_start` and
`bus_end`. A wait span stores the agent, category, and reason.

`plot_timeline(result)` draws:

- outstanding loads as pale intervals and shared-bus occupancy as solid bars;
- compute and epilogue engine occupancy;
- one aggregated row per wait category.

`result.summary()` prints the compact one-line version.

## What the protocols demonstrate

- **Ring buffering:** In `warp_specialized`, the producer runs ahead until all
  stages are full or waiting on consumers. The consumer waits for full slots.
  In `cp_async`, the same worker issues both copies and compute, so issuing a
  future copy delays the next compute issue.
- **Transaction barriers:** The producer announces one transaction unit before
  issuing TMA. The load completion supplies that unit. The consumer waits for a
  specific generation, so a later reuse cannot satisfy an earlier wait.
- **Buffer ownership:** A slot stays pinned from load issue through compute
  completion. The consumer releases it from the compute completion callback.
  Releasing at issue time is rejected, and forgetting to release deadlocks the
  producer.
- **Async compute groups:** MMAs are async jobs committed as groups. Release
  and barrier arrival happen when each job finishes. The epilogue waits for
  all groups before touching the accumulator.
- **Ping-pong:** Each stream waits for its own epilogue. While one consumer
  waits, the other stream can keep the compute engine busy. The shared
  epilogue engine serializes their stores.
- **Persistence:** A persistent stream reuses its barriers and ring across
  tiles and pays launch/prologue once. A nonpersistent worker pays it for every
  fresh pipeline and cannot prefetch across the boundary.

## Breaking the protocol

The TMA protocol accepts a `fault` override for showing diagnostics:

```python
from tiny_async_gemm import DeadlockError, ProtocolViolation, run_scenario

for fault in ("early_release", "missing_release", "future_phase", "stale_phase"):
    try:
        run_scenario("warp_specialized", fault=fault)
    except (ProtocolViolation, DeadlockError) as exc:
        print(f"{fault}: {exc}")
```

| Fault | Result |
|---|---|
| `early_release` | The consumer returns a slot while compute still reads it; the slot checker reports the offending consumer and tick. |
| `missing_release` | The producer fills the ring, waits forever for an empty slot, and the deadlock message names the producer and generation. |
| `future_phase` | The consumer waits for a generation that has not started. |
| `stale_phase` | The consumer reuses the previous generation token, passes the wait immediately, and then tries to read a slot whose load is still in flight. |

The protocol source is in [`tiny_async_gemm/protocols.py`](tiny_async_gemm/protocols.py).
Synchronization and slot checks live in
[`tiny_async_gemm/primitives.py`](tiny_async_gemm/primitives.py).

## Package layout

```text
tiny_async_gemm/
├── config.py       # machine timings, scenario specs, presets
├── core.py         # event loop, generator agents, waits, latches
├── engines.py      # load bus, compute engine, epilogue engine
├── primitives.py   # transaction barrier, async groups, tile slots
├── protocols.py    # synchronous, cp.async, and TMA protocols
├── results.py      # run_scenario, sweep, metrics
├── trace.py        # spans and busy-time accounting
└── visualize.py    # static timeline plots
tests/              # stdlib unittest suite
notebook_helpers.py # notebook-only printing and demo helpers
tiny_async_gemm_colab.ipynb  # guided CPU-only Colab labs
```

## Running in Colab

The notebook installs the `colab-setup` package from this repository and calls
`setup_notebook` to locate the package in a local checkout or sparse-clone the
repository into `/content`. It runs entirely on CPU, including when the
runtime has a T4 GPU.
