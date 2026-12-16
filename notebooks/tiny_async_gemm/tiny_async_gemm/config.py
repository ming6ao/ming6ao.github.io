"""Machine parameters and scenario presets."""

from __future__ import annotations

from dataclasses import dataclass, fields, replace
from types import MappingProxyType


@dataclass(frozen=True)
class MachineConfig:
    """Abstract timing parameters, measured in simulator ticks.

    These are deliberately not calibrated to a GPU. They describe one shared
    transfer bus, one tensor-compute engine, and one epilogue engine so that
    experiments isolate protocol effects.
    """

    load_ticks_per_unit: int = 16
    load_latency_ticks: int = 120
    tma_issue_ticks: int = 1
    cp_async_issue_ticks: int = 6
    async_mma_issue_ticks: int = 4
    mma_ticks: int = 32
    epilogue_ticks: int = 160

    def __post_init__(self) -> None:
        positive = (
            "load_ticks_per_unit",
            "load_latency_ticks",
            "mma_ticks",
        )
        non_negative = (
            "tma_issue_ticks",
            "cp_async_issue_ticks",
            "async_mma_issue_ticks",
            "epilogue_ticks",
        )
        for name in positive:
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        for name in non_negative:
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be non-negative")


@dataclass(frozen=True)
class ScenarioSpec:
    """Problem shape, parallelization, and protocol choices."""

    protocol: str
    k_tiles: int
    stages: int
    tiles: int = 1
    streams: int = 1
    persistent: bool = True
    max_pending_mma_groups: int | None = 2
    launch_ticks: int = 0
    prologue_ticks: int = 0
    fault: str | None = None

    def __post_init__(self) -> None:
        if self.protocol not in {"synchronous", "cp_async", "tma"}:
            raise ValueError(f"unknown protocol {self.protocol!r}")
        if self.k_tiles <= 0:
            raise ValueError("k_tiles must be positive")
        if self.stages <= 0:
            raise ValueError("stages must be positive")
        if self.protocol == "synchronous" and self.stages != 1:
            raise ValueError("the synchronous protocol has exactly one buffer")
        if self.protocol in {"synchronous", "cp_async"} and (
            self.tiles != 1 or self.streams != 1
        ):
            raise ValueError(
                f"{self.protocol} processes one tile on one worker; "
                "use the TMA protocol for streams and persistence"
            )
        if self.tiles <= 0 or self.streams <= 0:
            raise ValueError("tiles and streams must be positive")
        if self.tiles < self.streams:
            raise ValueError("tiles must be at least streams")
        if self.max_pending_mma_groups is not None and self.max_pending_mma_groups < 1:
            raise ValueError("max_pending_mma_groups must be positive or None")
        if self.launch_ticks < 0 or self.prologue_ticks < 0:
            raise ValueError("launch and prologue ticks must be non-negative")
        allowed_faults = {None, "early_release", "missing_release", "future_phase", "stale_phase"}
        if self.fault not in allowed_faults:
            raise ValueError(f"unknown fault {self.fault!r}")
        if self.fault is not None and self.protocol != "tma":
            raise ValueError("fault injection is only available for the TMA protocol")


SCENARIOS = MappingProxyType(
    {
        "synchronous": ScenarioSpec(
            protocol="synchronous",
            k_tiles=32,
            stages=1,
        ),
        "cp_async": ScenarioSpec(
            protocol="cp_async",
            k_tiles=32,
            stages=5,
        ),
        "warp_specialized": ScenarioSpec(
            protocol="tma",
            k_tiles=32,
            stages=5,
            max_pending_mma_groups=2,
        ),
        "ping_pong": ScenarioSpec(
            protocol="tma",
            k_tiles=16,
            stages=5,
            tiles=8,
            streams=2,
            max_pending_mma_groups=2,
        ),
        "persistent": ScenarioSpec(
            protocol="tma",
            k_tiles=16,
            stages=5,
            tiles=8,
            streams=2,
            max_pending_mma_groups=2,
            launch_ticks=80,
            prologue_ticks=60,
        ),
        "nonpersistent": ScenarioSpec(
            protocol="tma",
            k_tiles=16,
            stages=5,
            tiles=8,
            streams=2,
            persistent=False,
            max_pending_mma_groups=2,
            launch_ticks=80,
            prologue_ticks=60,
        ),
    }
)

SCENARIO_NAMES = tuple(SCENARIOS)

MACHINE_FIELDS = tuple(field.name for field in fields(MachineConfig))
SCENARIO_FIELDS = tuple(field.name for field in fields(ScenarioSpec))


def make_spec(name: str, **overrides: object) -> ScenarioSpec:
    if name not in SCENARIOS:
        raise KeyError(
            f"unknown scenario {name!r}; choose from {', '.join(SCENARIO_NAMES)}"
        )
    base = SCENARIOS[name]
    try:
        return replace(base, **overrides)
    except TypeError as exc:
        raise TypeError(
            f"unknown scenario parameter for {name!r}: {exc}. "
            f"Valid scenario parameters: {', '.join(SCENARIO_FIELDS)}"
        ) from exc
