"""Tiny Async GEMM Machine: a deterministic model of asynchronous GEMM pipelines.

The package is CPU-only and has no hard third-party dependencies. Matplotlib
is imported lazily by :mod:`tiny_async_gemm.visualize`.
"""

from .config import (
    MACHINE_FIELDS,
    SCENARIO_FIELDS,
    SCENARIO_NAMES,
    SCENARIOS,
    MachineConfig,
    ScenarioSpec,
    make_spec,
)
from .errors import DeadlockError, ProtocolViolation, SimulationError
from .results import Metrics, RunResult, run_scenario, sweep

__all__ = [
    "DeadlockError",
    "MACHINE_FIELDS",
    "MachineConfig",
    "Metrics",
    "ProtocolViolation",
    "RunResult",
    "SCENARIO_FIELDS",
    "SCENARIO_NAMES",
    "SCENARIOS",
    "ScenarioSpec",
    "SimulationError",
    "make_spec",
    "run_scenario",
    "sweep",
]
