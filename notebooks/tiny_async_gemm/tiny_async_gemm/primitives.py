"""Synchronization and ownership primitives for pipeline protocols."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from .core import WaitCommand, WaitSet
from .errors import ProtocolViolation


class TransactionBarrier:
    """A generation-based transaction barrier.

    Each generation requires a fixed number of arrivals and, optionally,
    transaction units announced by the producer. A generation completes only
    when both counts reach zero. Waiters capture a generation number, so a
    wait can never be satisfied by a later reuse of the barrier.

    The generation counter is monotonic. Hopper's mbarrier stores one parity
    bit instead; a pipeline that advances a stage by more than one generation
    before waiting would observe parity wrap-around. The protocol model keeps
    the explicit generation so stale-wait bugs are easier to diagnose.
    """

    def __init__(
        self,
        simulator: Any,
        name: str,
        *,
        arrivals: int = 1,
        category: str = "barrier",
    ) -> None:
        if arrivals <= 0:
            raise ValueError("a barrier needs at least one arrival")
        self.simulator = simulator
        self.name = name
        self.arrivals = int(arrivals)
        self.category = category
        self._generation = 0
        self._remaining_arrivals = self.arrivals
        self._remaining_tx = 0
        self._waiters = WaitSet(simulator, f"barrier {name}")

    @property
    def current_generation(self) -> int:
        """The generation currently accepting arrivals."""
        return self._generation

    @property
    def remaining_arrivals(self) -> int:
        return self._remaining_arrivals

    @property
    def remaining_tx(self) -> int:
        return self._remaining_tx

    def wait(
        self,
        generation: int,
        *,
        reason: str | None = None,
    ) -> WaitCommand:
        if generation > self._generation:
            raise ProtocolViolation(
                f"{self.name}: cannot wait for generation {generation}; "
                f"the current generation is {self._generation}"
            )
        return self._waiters.wait(
            lambda target=int(generation): self._generation > target,
            reason=reason or f"{self.name} generation {generation}",
            category=self.category,
        )

    def arrive(self) -> None:
        """Contribute one ordinary arrival to the current generation."""
        if self._remaining_arrivals <= 0:
            raise ProtocolViolation(
                f"{self.name}: arrival in generation {self._generation} "
                "exceeds the expected arrival count"
            )
        self._remaining_arrivals -= 1
        self._maybe_complete()

    def arrive_expect_tx(self, tx_units: int) -> None:
        """Arrive and announce transaction units awaited in this generation."""
        if tx_units <= 0:
            raise ProtocolViolation(
                f"{self.name}: arrive_expect_tx requires positive units, got {tx_units}"
            )
        if self._remaining_arrivals <= 0:
            raise ProtocolViolation(
                f"{self.name}: transaction announcement in generation "
                f"{self._generation} exceeds the expected arrival count"
            )
        self._remaining_arrivals -= 1
        self._remaining_tx += int(tx_units)
        self._maybe_complete()

    def complete_tx(
        self,
        tx_units: int,
        *,
        generation: int | None = None,
    ) -> None:
        """Complete transaction units for a specific generation."""
        if generation is None:
            generation = self._generation
        if generation != self._generation:
            raise ProtocolViolation(
                f"{self.name}: transaction completion for generation {generation} "
                f"arrived during generation {self._generation}"
            )
        if tx_units <= 0:
            raise ProtocolViolation(
                f"{self.name}: transaction completion requires positive units"
            )
        if tx_units > self._remaining_tx:
            raise ProtocolViolation(
                f"{self.name}: transaction completion of {tx_units} units exceeds "
                f"the {self._remaining_tx} units still expected in generation "
                f"{self._generation}"
            )
        self._remaining_tx -= int(tx_units)
        self._maybe_complete()

    def _maybe_complete(self) -> None:
        if self._remaining_arrivals != 0 or self._remaining_tx != 0:
            return
        self._generation += 1
        self._remaining_arrivals = self.arrivals
        self._remaining_tx = 0
        self._waiters.notify()


@dataclass
class _Group:
    jobs: list[Any]

    @property
    def done(self) -> bool:
        return all(job.done for job in self.jobs)


class AsyncGroupTracker:
    """Ordered groups with ``commit`` and ``wait_group(N)`` semantics.

    ``wait_group(N)`` waits until every committed group except the newest N
    is complete. This is the ordering rule used by both ``cp.async`` copy
    groups and WGMMA commit groups; a simple "pending count <= N" check would
    be wrong if newer work completed before older work.
    """

    def __init__(self, simulator: Any, name: str, *, category: str) -> None:
        self.simulator = simulator
        self.name = name
        self.category = category
        self._groups: list[_Group] = []
        self._waiters = WaitSet(simulator, f"groups {name}")
        self._max_pending = 0

    @property
    def groups_committed(self) -> int:
        return len(self._groups)

    @property
    def max_pending(self) -> int:
        return self._max_pending

    def _pending_count(self) -> int:
        pending = sum(1 for group in self._groups if not group.done)
        self._max_pending = max(self._max_pending, pending)
        return pending

    def pending(self) -> int:
        """Number of committed groups that are not complete yet."""
        return self._pending_count()

    def commit(self, jobs: list[Any]) -> None:
        if not jobs:
            raise ProtocolViolation(f"{self.name}: cannot commit an empty group")
        group = _Group(list(jobs))
        self._groups.append(group)
        for job in group.jobs:
            job.add_done_callback(self._on_job_done)
        self._pending_count()
        self._waiters.notify()

    def _on_job_done(self, _job: Any) -> None:
        self._pending_count()
        self._waiters.notify()

    def wait_group(self, keep_pending: int) -> WaitCommand:
        """Wait until at most the newest ``keep_pending`` groups remain incomplete."""
        if keep_pending < 0:
            raise ProtocolViolation(
                f"{self.name}: wait_group requires a non-negative count"
            )
        groups = self._groups
        cutoff = max(0, len(groups) - int(keep_pending))
        return self._waiters.wait(
            lambda: all(group.done for group in groups[:cutoff]),
            reason=f"{self.name}: wait_group({keep_pending})",
            category=self.category,
        )


class Lease:
    """One consumer's permission to hold a shared-memory slot."""

    def __init__(self, slot: "TileSlot", owner: str) -> None:
        self._slot = slot
        self.owner = owner
        self.active = True

    def release(self) -> None:
        if not self.active:
            raise ProtocolViolation(
                f"{self.owner}: attempted to release its lease on "
                f"{self._slot.name} twice"
            )
        self._slot._release(self)


class TileSlot:
    """One shared-memory tile buffer with ownership and hazard checks."""

    def __init__(self, simulator: Any, name: str, index: int) -> None:
        self.simulator = simulator
        self.name = name
        self.index = index
        self.loading = False
        self.full = False
        self._leases = 0
        self._active_reads = 0
        self.load_count = 0
        self.read_count = 0

    @property
    def active_leases(self) -> int:
        return self._leases

    @property
    def active_reads(self) -> int:
        return self._active_reads

    def _state(self) -> str:
        if self.loading:
            return "loading"
        if self.full:
            return f"full with {self._leases} lease(s) and {self._active_reads} active read(s)"
        return "empty"

    def begin_load(self, owner: str) -> None:
        if self.loading:
            raise ProtocolViolation(
                f"{owner}: attempted to start a second load into {self.name} "
                "while a load is already in flight"
            )
        if self.full or self._leases or self._active_reads:
            raise ProtocolViolation(
                f"{owner}: attempted to overwrite {self.name} while it is {self._state()}"
            )
        self.loading = True

    def finish_load(self, owner: str) -> None:
        if not self.loading:
            raise ProtocolViolation(
                f"{owner}: load completion for {self.name}, but no load is in flight"
            )
        self.loading = False
        self.full = True
        self.load_count += 1

    def acquire_lease(self, owner: str) -> Lease:
        if self.loading:
            raise ProtocolViolation(
                f"{owner}: attempted to read {self.name} while its load is still in flight"
            )
        if not self.full:
            raise ProtocolViolation(
                f"{owner}: attempted to read {self.name} while it is empty"
            )
        self._leases += 1
        return Lease(self, owner)

    def begin_read(self, owner: str) -> None:
        if self.loading or not self.full:
            raise ProtocolViolation(
                f"{owner}: attempted to begin reading {self.name} while it is "
                f"{self._state()}"
            )
        if self._leases <= 0:
            raise ProtocolViolation(
                f"{owner}: attempted to read {self.name} without holding a lease"
            )
        self._active_reads += 1
        self.read_count += 1

    def end_read(self, owner: str | None = None) -> None:
        if self._active_reads <= 0:
            raise ProtocolViolation(
                f"{owner or 'reader'}: end_read called on {self.name} with no active read"
            )
        self._active_reads -= 1

    def _release(self, lease: Lease) -> None:
        if self._active_reads:
            raise ProtocolViolation(
                f"{lease.owner}: released a lease on {self.name} while "
                f"{self._active_reads} compute operation(s) are still reading it"
            )
        lease.active = False
        self._leases -= 1
        if self._leases == 0 and self._active_reads == 0:
            self.full = False
