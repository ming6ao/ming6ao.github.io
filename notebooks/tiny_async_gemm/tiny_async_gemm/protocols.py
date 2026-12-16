"""Pipeline protocols expressed as generator-based agents.

The protocols intentionally stay small. Each one mirrors the structure of a
kernel rather than calling a generic pipeline framework.
"""

from __future__ import annotations

from typing import Any, Generator

from .config import MachineConfig, ScenarioSpec
from .core import Command, Latch, Simulator, Sleep
from .engines import Machine
from .primitives import AsyncGroupTracker, TileSlot, TransactionBarrier


AgentProgram = Generator[Command, Any, None]


def run_synchronous(simulator: Simulator, machine: Machine, spec: ScenarioSpec) -> None:
    simulator.spawn(
        "worker",
        _synchronous_worker(simulator, machine, spec, spec.k_tiles),
    )


def _synchronous_worker(
    simulator: Simulator,
    machine: Machine,
    spec: ScenarioSpec,
    k_tiles: int,
) -> AgentProgram:
    config = machine.config
    slot = TileSlot(simulator, "worker.slot[0]", 0)
    for k in range(k_tiles):
        slot.begin_load("worker")
        load = machine.load.submit(f"worker.load[k={k}]")
        yield load.wait(category="load", reason=f"load[k={k}]")
        slot.finish_load("worker")

        lease = slot.acquire_lease("worker")
        slot.begin_read("worker")
        compute = machine.compute.submit(f"worker.mma[k={k}]", config.mma_ticks)
        yield compute.wait(category="compute", reason=f"mma[k={k}]")
        slot.end_read("worker")
        lease.release()

    if config.epilogue_ticks > 0:
        epilogue = machine.epilogue.submit("worker.epilogue", config.epilogue_ticks)
        yield epilogue.wait(category="epilogue", reason="epilogue")


def run_cp_async(simulator: Simulator, machine: Machine, spec: ScenarioSpec) -> None:
    simulator.spawn(
        "worker",
        _cp_async_worker(simulator, machine, spec),
    )


def _cp_async_worker(
    simulator: Simulator,
    machine: Machine,
    spec: ScenarioSpec,
) -> AgentProgram:
    config = machine.config
    k_tiles = spec.k_tiles
    stages = spec.stages
    slots = [
        TileSlot(simulator, f"worker.slot[{stage}]", stage) for stage in range(stages)
    ]
    groups = AsyncGroupTracker(simulator, "worker.cp_async", category="copy groups")
    prefetch = min(stages, k_tiles)

    def issue_copy(k: int) -> AgentProgram:
        slot = slots[k % stages]
        slot.begin_load("worker")
        yield Sleep(config.cp_async_issue_ticks)
        load = machine.load.submit(f"worker.cp_async[k={k}]")
        groups.commit([load])

    for k in range(prefetch):
        yield from issue_copy(k)

    for k in range(k_tiles):
        # Group k must complete before its tile can be consumed. The newest
        # min(prefetch - 1, remaining) groups are allowed to stay in flight.
        keep_pending = min(prefetch - 1, k_tiles - 1 - k)
        yield groups.wait_group(keep_pending)

        slot = slots[k % stages]
        slot.finish_load("worker")
        lease = slot.acquire_lease("worker")
        slot.begin_read("worker")
        compute = machine.compute.submit(f"worker.mma[k={k}]", config.mma_ticks)
        yield compute.wait(category="compute", reason=f"mma[k={k}]")
        slot.end_read("worker")
        lease.release()

        next_k = k + prefetch
        if next_k < k_tiles:
            yield from issue_copy(next_k)

    if config.epilogue_ticks > 0:
        epilogue = machine.epilogue.submit("worker.epilogue", config.epilogue_ticks)
        yield epilogue.wait(category="epilogue", reason="epilogue")


def run_tma_streams(simulator: Simulator, machine: Machine, spec: ScenarioSpec) -> None:
    """Start one persistent worker per stream; each worker owns a pipeline."""
    for stream in range(spec.streams):
        tile_ids = list(range(stream, spec.tiles, spec.streams))
        simulator.spawn(
            f"stream{stream}",
            _stream_worker(simulator, machine, spec, stream, tile_ids),
        )


def _stream_worker(
    simulator: Simulator,
    machine: Machine,
    spec: ScenarioSpec,
    stream_id: int,
    tile_ids: list[int],
) -> AgentProgram:
    config = machine.config
    startup = spec.launch_ticks + spec.prologue_ticks

    if spec.persistent:
        if startup:
            yield Sleep(startup)
        latch = _start_tma_pipeline(
            simulator,
            machine,
            spec,
            prefix=f"s{stream_id}",
            tiles=len(tile_ids),
        )
        yield latch.wait()
        return

    for local_index, _tile_id in enumerate(tile_ids):
        if startup:
            yield Sleep(startup)
        latch = _start_tma_pipeline(
            simulator,
            machine,
            spec,
            prefix=f"w{stream_id}.t{local_index}",
            tiles=1,
        )
        yield latch.wait()


def _start_tma_pipeline(
    simulator: Simulator,
    machine: Machine,
    spec: ScenarioSpec,
    *,
    prefix: str,
    tiles: int,
) -> Latch:
    stages = spec.stages
    slots = [
        TileSlot(simulator, f"{prefix}.slot[{stage}]", stage) for stage in range(stages)
    ]
    full = [
        TransactionBarrier(
            simulator,
            f"{prefix}.full[{stage}]",
            arrivals=1,
            category="full buffer",
        )
        for stage in range(stages)
    ]
    empty = [
        TransactionBarrier(
            simulator,
            f"{prefix}.empty[{stage}]",
            arrivals=1,
            category="empty buffer",
        )
        for stage in range(stages)
    ]

    latch = Latch(simulator, 2, prefix)
    producer = simulator.spawn(
        f"{prefix}.producer",
        _tma_producer(simulator, machine, spec, prefix, slots, full, empty, tiles),
    )
    consumer = simulator.spawn(
        f"{prefix}.consumer",
        _tma_consumer(simulator, machine, spec, prefix, slots, full, empty, tiles),
    )
    producer.add_done_callback(lambda _agent: latch.done())
    consumer.add_done_callback(lambda _agent: latch.done())
    return latch


def _tma_producer(
    simulator: Simulator,
    machine: Machine,
    spec: ScenarioSpec,
    prefix: str,
    slots: list[TileSlot],
    full: list[TransactionBarrier],
    empty: list[TransactionBarrier],
    tiles: int,
) -> AgentProgram:
    config = machine.config
    stages = spec.stages
    next_empty_generation = [-1] * stages
    owner = f"{prefix}.producer"
    index = 0

    for tile in range(tiles):
        for k in range(spec.k_tiles):
            stage = index % stages
            slot = slots[stage]

            # The first wait for a stage uses generation -1, which is already
            # complete because the buffer starts empty. Each consumer release
            # completes one generation; wait for it before overwriting.
            yield empty[stage].wait(next_empty_generation[stage])
            next_empty_generation[stage] = empty[stage].current_generation

            slot.begin_load(owner)
            full_generation = full[stage].current_generation
            full[stage].arrive_expect_tx(1)
            yield Sleep(config.tma_issue_ticks)
            load = machine.load.submit(f"{prefix}.tma[t={tile},k={k}]")

            def complete_load(
                _job: Any,
                *,
                target_slot: TileSlot = slot,
                target_full: TransactionBarrier = full[stage],
                generation: int = full_generation,
            ) -> None:
                target_slot.finish_load(owner)
                target_full.complete_tx(1, generation=generation)

            load.add_done_callback(complete_load)
            index += 1


def _tma_consumer(
    simulator: Simulator,
    machine: Machine,
    spec: ScenarioSpec,
    prefix: str,
    slots: list[TileSlot],
    full: list[TransactionBarrier],
    empty: list[TransactionBarrier],
    tiles: int,
) -> AgentProgram:
    config = machine.config
    stages = spec.stages
    owner = f"{prefix}.consumer"
    next_full_generation = [0] * stages
    groups = AsyncGroupTracker(simulator, f"{prefix}.mma", category="mma groups")
    index = 0

    for tile in range(tiles):
        for k in range(spec.k_tiles):
            stage = index % stages
            slot = slots[stage]
            target_generation = next_full_generation[stage]

            if spec.fault == "future_phase":
                yield full[stage].wait(target_generation + 1)
            elif spec.fault == "stale_phase" and target_generation > 0:
                # Reuse the previous generation's token. It is already
                # complete, so this wait returns immediately without waiting
                # for the load that makes this reuse ready.
                yield full[stage].wait(target_generation - 1)
            else:
                yield full[stage].wait(target_generation)
            next_full_generation[stage] += 1

            lease = slot.acquire_lease(owner)
            slot.begin_read(owner)
            yield Sleep(config.async_mma_issue_ticks)
            compute = machine.compute.submit(
                f"{prefix}.mma[t={tile},k={k}]",
                config.mma_ticks,
            )

            if spec.fault == "early_release":
                # Deliberately wrong: the compute job was issued but has not
                # finished reading this shared-memory slot.
                lease.release()

            def finish_reading(
                _job: Any,
                *,
                target_slot: TileSlot = slot,
                target_lease: Any = lease,
                empty_barrier: TransactionBarrier = empty[stage],
            ) -> None:
                target_slot.end_read(owner)
                if spec.fault == "missing_release":
                    # Deliberately wrong: the buffer is never returned, so
                    # the producer eventually blocks forever.
                    return
                target_lease.release()
                empty_barrier.arrive()

            compute.add_done_callback(finish_reading)
            groups.commit([compute])
            if spec.max_pending_mma_groups is not None:
                yield groups.wait_group(spec.max_pending_mma_groups - 1)
            index += 1

        # The epilogue consumes the accumulator, so every matrix-multiply
        # group for this tile must have completed.
        yield groups.wait_group(0)
        if config.epilogue_ticks > 0:
            epilogue = machine.epilogue.submit(
                f"{prefix}.epilogue[t={tile}]",
                config.epilogue_ticks,
            )
            yield epilogue.wait(category="epilogue", reason=f"epilogue[t={tile}]")
