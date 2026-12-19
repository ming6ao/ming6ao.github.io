"""Presentation helpers for the tiny_async_gemm notebook."""

from __future__ import annotations

from tiny_async_gemm import DeadlockError, ProtocolViolation, run_scenario


def show_results(results) -> None:
    """Print the main metrics for a list of run results."""
    for result in results:
        m = result.metrics
        print(
            f"{result.scenario:17} makespan={m.makespan:5d}  "
            f"compute={m.compute_utilization:5.1%}  "
            f"load_bus={m.load_utilization:5.1%}  "
            f"epilogue={m.epilogue_utilization:5.1%}"
        )


def reuse_per_loaded_element(rows: int, cols: int) -> float:
    return 2.0 * rows * cols / (rows + cols)


def print_reuse_tables() -> None:
    print("Thread register microtiles (FLOPs per loaded element):")
    for rows, cols in [(4, 4), (8, 4), (8, 8), (16, 8)]:
        print(f"  {rows:2d} x {cols:<2d}: {reuse_per_loaded_element(rows, cols):5.1f}")

    print("\nCTA output tiles (FLOPs per element loaded from global per k-slice):")
    for rows, cols in [(64, 64), (128, 64), (128, 128), (256, 128)]:
        print(f"  {rows:3d} x {cols:<3d}: {reuse_per_loaded_element(rows, cols):5.1f}")

    m = n = 8192
    extra_mib = 2 * m * n * 4 / 2**20
    print(f"\nA separate bias+ReLU pass over an {m}x{n} float32 C moves {extra_mib:.0f} MiB extra.")


def show_pending_results(results) -> None:
    for result in results:
        limit = result.spec.max_pending_mma_groups
        label = "unbounded" if limit is None else str(limit)
        waits = result.metrics.stall_ticks.get("mma groups", 0)
        print(
            f"pending<={label:9}  makespan={result.makespan:5d}  "
            f"compute={result.metrics.compute_utilization:5.1%}  "
            f"mma-group waits={waits:5d} ticks"
        )


def show_epilogue_sweep(epilogue_values, single, pair) -> None:
    for ticks, one, two in zip(epilogue_values, single, pair):
        print(
            f"epilogue={ticks:3d}  one={one.makespan:5d}  two={two.makespan:5d}  "
            f"compute util {one.metrics.compute_utilization:5.1%} -> "
            f"{two.metrics.compute_utilization:5.1%}"
        )


def run_fault_demo() -> None:
    for fault in ("early_release", "missing_release", "future_phase", "stale_phase"):
        try:
            run_scenario("warp_specialized", fault=fault)
        except (ProtocolViolation, DeadlockError) as exc:
            print(f"[{fault}] {type(exc).__name__}:\n  {exc}\n")
        else:
            print(f"[{fault}] no error reported (unexpected)\n")
