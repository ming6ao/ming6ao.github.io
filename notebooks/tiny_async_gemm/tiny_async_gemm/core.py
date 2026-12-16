"""Deterministic event loop and generator-based agents.

Agents are ordinary Python generators. Yielding a command suspends the agent
until that command completes. This lets a pipeline read almost like CUDA
pseudocode without using operating-system threads.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass
from typing import Callable, Generator, Iterable, Any

from .errors import DeadlockError, ProtocolViolation, SimulationError
from .trace import Trace


class WaitSet:
    """A collection of blocked agents, each waiting on its own predicate."""

    def __init__(self, simulator: "Simulator", name: str) -> None:
        self.simulator = simulator
        self.name = name
        self._waiters: list[_Waiter] = []

    def wait(
        self,
        predicate: Callable[[], bool],
        *,
        reason: str | None = None,
        category: str = "wait",
    ) -> "WaitCommand":
        return WaitCommand(
            self,
            predicate,
            reason=reason or self.name,
            category=category,
        )

    def _add(self, waiter: "_Waiter") -> None:
        self._waiters.append(waiter)

    def notify(self) -> None:
        """Wake every waiter whose condition is now true."""
        if not self._waiters:
            return
        remaining: list[_Waiter] = []
        ready: list[_Waiter] = []
        for waiter in self._waiters:
            if waiter.predicate():
                ready.append(waiter)
            else:
                remaining.append(waiter)
        self._waiters = remaining
        now = self.simulator.now
        for waiter in ready:
            self.simulator.trace.add_span(
                "wait",
                waiter.category,
                waiter.start,
                now,
                agent=waiter.agent.name,
                category=waiter.category,
                reason=waiter.reason,
            )
            self.simulator.schedule_now(
                lambda waiter=waiter: waiter.agent.resume(None),
                label=f"wake {waiter.agent.name}",
            )


@dataclass
class _Waiter:
    agent: "Agent"
    predicate: Callable[[], bool]
    reason: str
    category: str
    start: int


class Command:
    """Something an agent can yield."""

    def start(self, agent: "Agent") -> None:  # pragma: no cover - interface
        raise NotImplementedError


class WaitCommand(Command):
    def __init__(
        self,
        wait_set: WaitSet,
        predicate: Callable[[], bool],
        *,
        reason: str,
        category: str,
    ) -> None:
        self.wait_set = wait_set
        self.predicate = predicate
        self.reason = reason
        self.category = category

    def start(self, agent: "Agent") -> None:
        if self.predicate():
            agent.simulator.schedule_now(
                lambda: agent.resume(None), label=f"continue {agent.name}"
            )
            return
        agent.waiting_on = self.reason
        self.wait_set._add(
            _Waiter(
                agent=agent,
                predicate=self.predicate,
                reason=self.reason,
                category=self.category,
                start=agent.simulator.now,
            )
        )


class Sleep(Command):
    """Advance the simulation clock without blocking any engine."""

    def __init__(self, ticks: int) -> None:
        if ticks < 0:
            raise ProtocolViolation(f"sleep duration must be non-negative, got {ticks}")
        self.ticks = int(ticks)

    def start(self, agent: "Agent") -> None:
        if self.ticks == 0:
            agent.simulator.schedule_now(
                lambda: agent.resume(None), label=f"continue {agent.name}"
            )
        else:
            agent.simulator.schedule(
                self.ticks,
                lambda: agent.resume(None),
                label=f"sleep {agent.name}",
            )


class Agent:
    """A coroutine scheduled by the simulator."""

    def __init__(
        self,
        simulator: "Simulator",
        name: str,
        program: Generator[Command, Any, Any],
    ) -> None:
        self.simulator = simulator
        self.name = name
        self.program = program
        self.done = False
        self.finish_time: int | None = None
        self.waiting_on: str | None = None
        self._done_callbacks: list[Callable[["Agent"], None]] = []

    def add_done_callback(self, callback: Callable[["Agent"], None]) -> None:
        if self.done:
            callback(self)
        else:
            self._done_callbacks.append(callback)

    def resume(self, value: Any = None) -> None:
        if self.done:
            return
        self.waiting_on = None
        try:
            command = self.program.send(value)
        except StopIteration:
            self._finish()
            return
        except SimulationError as exc:
            raise type(exc)(
                f"agent {self.name} at t={self.simulator.now}: {exc}"
            ) from exc
        except Exception as exc:  # pragma: no cover - defensive context
            raise SimulationError(
                f"agent {self.name} failed at t={self.simulator.now}: "
                f"{type(exc).__name__}: {exc}"
            ) from exc
        command.start(self)

    def _finish(self) -> None:
        self.done = True
        self.waiting_on = None
        self.finish_time = self.simulator.now
        callbacks = list(self._done_callbacks)
        self._done_callbacks.clear()
        for callback in callbacks:
            callback(self)


class Latch:
    """A one-shot barrier that completes after a fixed number of events."""

    def __init__(self, simulator: "Simulator", count: int, name: str) -> None:
        if count <= 0:
            raise ValueError("latch count must be positive")
        self.simulator = simulator
        self.name = name
        self.remaining = count
        self._waiters = WaitSet(simulator, f"latch {name}")

    def done(self) -> None:
        if self.remaining <= 0:
            raise ProtocolViolation(f"latch {self.name} completed more than once")
        self.remaining -= 1
        if self.remaining == 0:
            self._waiters.notify()

    def wait(self) -> WaitCommand:
        return self._waiters.wait(
            lambda: self.remaining == 0,
            reason=f"latch {self.name}",
            category="scheduler",
        )


class Simulator:
    """Discrete-event simulator with integer time and deterministic ordering."""

    def __init__(self, *, max_events: int = 2_000_000) -> None:
        self.now = 0
        self.trace = Trace()
        self.agents: list[Agent] = []
        self._queue: list[tuple[int, int, str, Callable[[], None]]] = []
        self._sequence = 0
        self._events_run = 0
        self._max_events = int(max_events)
        self._failed: SimulationError | None = None

    def schedule(
        self,
        delay: int,
        callback: Callable[[], None],
        *,
        label: str = "",
    ) -> None:
        if delay < 0:
            raise ProtocolViolation(f"cannot schedule an event {delay} ticks in the past")
        self.schedule_at(self.now + int(delay), callback, label=label)

    def schedule_at(
        self,
        when: int,
        callback: Callable[[], None],
        *,
        label: str = "",
    ) -> None:
        if when < self.now:
            raise ProtocolViolation(
                f"cannot schedule event at t={when}: clock is already at t={self.now}"
            )
        heapq.heappush(
            self._queue,
            (int(when), self._sequence, label, callback),
        )
        self._sequence += 1

    def schedule_now(
        self,
        callback: Callable[[], None],
        *,
        label: str = "",
    ) -> None:
        self.schedule_at(self.now, callback, label=label)

    def spawn(
        self,
        name: str,
        program: Generator[Command, Any, Any],
    ) -> Agent:
        agent = Agent(self, name, program)
        self.agents.append(agent)
        self.schedule_now(lambda: agent.resume(None), label=f"start {name}")
        return agent

    def run(self) -> None:
        while self._queue:
            when, _sequence, label, callback = heapq.heappop(self._queue)
            self.now = when
            self._events_run += 1
            if self._events_run > self._max_events:
                raise SimulationError(
                    f"event limit of {self._max_events} exceeded at t={when}; "
                    "this usually means a zero-time loop or livelock"
                )
            try:
                callback()
            except SimulationError:
                raise
            except Exception as exc:  # pragma: no cover - defensive context
                raise SimulationError(
                    f"event {label!r} failed at t={when}: "
                    f"{type(exc).__name__}: {exc}"
                ) from exc

        blocked = [agent for agent in self.agents if not agent.done]
        if blocked:
            descriptions = "; ".join(
                f"{agent.name} waits for {agent.waiting_on or '<unknown>'}"
                for agent in blocked
            )
            raise DeadlockError(
                f"deadlock at t={self.now}: no runnable events remain; {descriptions}"
            )
