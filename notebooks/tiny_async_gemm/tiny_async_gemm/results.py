"""Running scenarios and summarizing their traces."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

from .config import (
    MACHINE_FIELDS,
    SCENARIO_FIELDS,
    MachineConfig,
    ScenarioSpec,
    make_spec,
)
from .core import Simulator
from .engines import Machine
from .errors import SimulationError
from .protocols import run_cp_async, run_synchronous, run_tma_streams
from .trace import Trace


@dataclass(frozen=True)
class Metrics:
    makespan: int
    tiles_computed: int
    tiles_stored: int
    load_jobs: int
    mma_jobs: int
    epilogue_jobs: int
    load_busy: int
    compute_busy: int
    epilogue_busy: int
    load_utilization: float
    compute_utilization: float
    epilogue_utilization: float
    first_compute_start: int | None
    last_compute_end: int | None
    stall_ticks: dict[str, int]


@dataclass(frozen=True)
class RunResult:
    scenario: str
    spec: ScenarioSpec
    machine: MachineConfig
    trace: Trace
    metrics: Metrics

    @property
    def makespan(self) -> int:
        return self.metrics.makespan

    def summary(self) -> str:
        m = self.metrics
        stalls = ", ".join(
            f"{category}={ticks}" for category, ticks in m.stall_ticks.items()
        ) or "none"
        return (
            f"{self.scenario}: makespan={m.makespan}, "
            f"compute_util={m.compute_utilization:.1%}, "
            f"load_util={m.load_utilization:.1%}, "
            f"epilogue_util={m.epilogue_utilization:.1%}, "
            f"tiles={m.tiles_computed}/{m.tiles_stored}, stalls: {stalls}"
        )

    def __repr__(self) -> str:
        return f"<RunResult {self.summary()}>"


def _compute_metrics(simulator: Simulator, spec: ScenarioSpec) -> Metrics:
    agents = simulator.agents
    if not agents or any(agent.finish_time is None for agent in agents):
        raise SimulationError("cannot summarize a simulation with unfinished agents")
    makespan = max(agent.finish_time or 0 for agent in agents)

    trace = simulator.trace
    compute_spans = trace.of_kind("compute")
    epilogue_spans = trace.of_kind("epilogue")
    load_spans = trace.of_kind("load")

    if compute_spans and len(compute_spans) % spec.k_tiles != 0:
        raise SimulationError(
            f"{len(compute_spans)} compute jobs is not a multiple of "
            f"{spec.k_tiles} k-tiles"
        )

    load_busy = trace.busy_ticks("load")
    compute_busy = trace.busy_ticks("compute")
    epilogue_busy = trace.busy_ticks("epilogue")

    def utilization(busy: int) -> float:
        return busy / makespan if makespan > 0 else 0.0

    stalls: dict[str, int] = {}
    for span in trace.of_kind("wait"):
        category = str(span.meta.get("category", span.label))
        if category == "scheduler":
            continue
        stalls[category] = stalls.get(category, 0) + (span.end - span.start)

    first_compute = min((span.start for span in compute_spans), default=None)
    last_compute = max((span.end for span in compute_spans), default=None)

    return Metrics(
        makespan=makespan,
        tiles_computed=len(compute_spans) // spec.k_tiles,
        tiles_stored=len(epilogue_spans),
        load_jobs=len(load_spans),
        mma_jobs=len(compute_spans),
        epilogue_jobs=len(epilogue_spans),
        load_busy=load_busy,
        compute_busy=compute_busy,
        epilogue_busy=epilogue_busy,
        load_utilization=utilization(load_busy),
        compute_utilization=utilization(compute_busy),
        epilogue_utilization=utilization(epilogue_busy),
        first_compute_start=first_compute,
        last_compute_end=last_compute,
        stall_ticks=stalls,
    )


def run_scenario(
    name: str,
    *,
    machine: MachineConfig | None = None,
    **overrides: Any,
) -> RunResult:
    """Run one named scenario and return its trace and derived metrics."""
    if machine is None:
        machine = MachineConfig()
    if not isinstance(machine, MachineConfig):
        raise TypeError("machine must be a MachineConfig instance")
    spec = make_spec(name, **overrides)

    simulator = Simulator()
    model = Machine(simulator, machine)

    if spec.protocol == "synchronous":
        run_synchronous(simulator, model, spec)
    elif spec.protocol == "cp_async":
        run_cp_async(simulator, model, spec)
    elif spec.protocol == "tma":
        run_tma_streams(simulator, model, spec)
    else:  # pragma: no cover - guarded by ScenarioSpec validation
        raise SimulationError(f"unknown protocol {spec.protocol!r}")

    simulator.run()
    metrics = _compute_metrics(simulator, spec)
    return RunResult(
        scenario=name,
        spec=spec,
        machine=machine,
        trace=simulator.trace,
        metrics=metrics,
    )


def sweep(
    name: str,
    parameter: str,
    values: list[Any] | tuple[Any, ...],
    *,
    machine: MachineConfig | None = None,
    **overrides: Any,
) -> list[RunResult]:
    """Run a scenario once per value of a scenario or machine parameter."""
    base_machine = machine if machine is not None else MachineConfig()
    if parameter in MACHINE_FIELDS:
        return [
            run_scenario(
                name,
                machine=replace(base_machine, **{parameter: value}),
                **overrides,
            )
            for value in values
        ]
    if parameter in SCENARIO_FIELDS:
        return [
            run_scenario(
                name,
                machine=base_machine,
                **{**overrides, parameter: value},
            )
            for value in values
        ]
    raise ValueError(
        f"unknown sweep parameter {parameter!r}; expected one of "
        f"{', '.join((*SCENARIO_FIELDS, *MACHINE_FIELDS))}"
    )
