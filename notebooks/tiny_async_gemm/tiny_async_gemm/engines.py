"""Asynchronous engines: shared load fabric, matrix compute, and epilogue."""

from __future__ import annotations

from typing import Any, Callable

from .config import MachineConfig
from .core import WaitCommand, WaitSet
from .errors import ProtocolViolation


class Job:
    """One asynchronous operation tracked by the simulator."""

    def __init__(self, simulator: Any, kind: str, label: str) -> None:
        self.simulator = simulator
        self.kind = kind
        self.label = label
        self.issue_time = simulator.now
        self.start_time: int | None = None
        self.finish_time: int | None = None
        self.done = False
        self._callbacks: list[Callable[["Job"], None]] = []
        self._waiters = WaitSet(simulator, f"job {label}")

    def add_done_callback(self, callback: Callable[["Job"], None]) -> None:
        if self.done:
            callback(self)
        else:
            self._callbacks.append(callback)

    def wait(
        self,
        *,
        category: str = "job",
        reason: str | None = None,
    ) -> WaitCommand:
        return self._waiters.wait(
            lambda: self.done,
            reason=reason or self.label,
            category=category,
        )

    def _finish(self) -> None:
        if self.done:
            raise ProtocolViolation(f"job {self.label} completed twice")
        self.done = True
        self.finish_time = self.simulator.now
        callbacks = list(self._callbacks)
        self._callbacks.clear()
        for callback in callbacks:
            callback(self)
        self._waiters.notify()


class LoadJob(Job):
    def __init__(self, simulator: Any, label: str, units: int) -> None:
        super().__init__(simulator, "load", label)
        self.units = units
        self.bus_start: int | None = None
        self.bus_end: int | None = None


class LoadEngine:
    """A shared transfer bus with pipelined latency.

    Transfers reserve consecutive intervals on one bus, so back-to-back copies
    can be in flight together. Each job then completes ``latency`` ticks after
    its bus interval ends. The bus is shared by TMA and ``cp.async`` so their
    comparisons differ only in issue cost and synchronization, not bandwidth.
    """

    def __init__(self, simulator: Any, config: MachineConfig) -> None:
        self.simulator = simulator
        self.config = config
        self.bus_free = 0
        self.busy_intervals: list[tuple[int, int]] = []
        self.jobs: list[LoadJob] = []

    def submit(self, label: str, units: int = 1) -> LoadJob:
        if units <= 0:
            raise ProtocolViolation(f"load {label}: units must be positive")
        simulator = self.simulator
        issue = simulator.now
        bus_start = max(issue, self.bus_free)
        bus_ticks = int(units) * self.config.load_ticks_per_unit
        bus_end = bus_start + bus_ticks
        self.bus_free = bus_end
        complete = bus_end + self.config.load_latency_ticks

        job = LoadJob(simulator, label, int(units))
        job.start_time = bus_start
        job.bus_start = bus_start
        job.bus_end = bus_end
        self.busy_intervals.append((bus_start, bus_end))
        self.jobs.append(job)
        simulator.trace.add_span(
            "load",
            label,
            issue,
            complete,
            bus_start=bus_start,
            bus_end=bus_end,
            units=int(units),
        )
        simulator.schedule_at(complete, job._finish, label=f"complete load {label}")
        return job


class ProcessingEngine:
    """A FIFO, non-preemptive engine for compute or epilogue jobs."""

    def __init__(self, simulator: Any, kind: str) -> None:
        self.simulator = simulator
        self.kind = kind
        self.free_time = 0
        self.busy_intervals: list[tuple[int, int]] = []
        self.jobs: list[Job] = []

    def submit(self, label: str, duration: int) -> Job:
        if duration <= 0:
            raise ProtocolViolation(
                f"{self.kind} job {label}: duration must be positive, got {duration}"
            )
        simulator = self.simulator
        start = max(simulator.now, self.free_time)
        finish = start + int(duration)
        self.free_time = finish

        job = Job(simulator, self.kind, label)
        job.start_time = start
        self.busy_intervals.append((start, finish))
        self.jobs.append(job)
        simulator.trace.add_span(self.kind, label, start, finish)
        simulator.schedule_at(finish, job._finish, label=f"complete {self.kind} {label}")
        return job


class Machine:
    """The engines belonging to one GPU model."""

    def __init__(self, simulator: Any, config: MachineConfig) -> None:
        self.simulator = simulator
        self.config = config
        self.load = LoadEngine(simulator, config)
        self.compute = ProcessingEngine(simulator, "compute")
        self.epilogue = ProcessingEngine(simulator, "epilogue")
