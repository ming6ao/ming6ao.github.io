from __future__ import annotations

import unittest

from tiny_async_gemm.core import Simulator, Sleep
from tiny_async_gemm.errors import ProtocolViolation
from tiny_async_gemm.primitives import (
    AsyncGroupTracker,
    TileSlot,
    TransactionBarrier,
)


class DummyJob:
    def __init__(self) -> None:
        self.done = False
        self._callbacks = []

    def add_done_callback(self, callback) -> None:
        if self.done:
            callback(self)
        else:
            self._callbacks.append(callback)

    def finish(self) -> None:
        self.done = True
        for callback in list(self._callbacks):
            callback(self)


class BarrierTests(unittest.TestCase):
    def test_transaction_barrier_waits_for_arrivals_and_transactions(self) -> None:
        sim = Simulator()
        barrier = TransactionBarrier(sim, "full", arrivals=1, category="full buffer")
        woke: list[int] = []

        def consumer():
            yield barrier.wait(0)
            woke.append(sim.now)

        def producer():
            yield Sleep(3)
            barrier.arrive_expect_tx(4)
            # Still incomplete: four transaction units are outstanding.
            sim.schedule(4, lambda: barrier.complete_tx(4, generation=0))

        sim.spawn("consumer", consumer())
        sim.spawn("producer", producer())
        sim.run()

        self.assertEqual(woke, [7])
        span = sim.trace.of_kind("wait")[0]
        self.assertEqual((span.start, span.end), (0, 7))
        self.assertEqual(span.meta["category"], "full buffer")

    def test_late_wait_on_completed_generation_returns_immediately(self) -> None:
        sim = Simulator()
        barrier = TransactionBarrier(sim, "done", arrivals=1)
        seen: list[int] = []

        def program():
            barrier.arrive()
            # Generation 0 is already complete. The wait must not suspend.
            yield barrier.wait(0)
            seen.append(sim.now)
            yield Sleep(0)
            seen.append(sim.now)

        sim.spawn("late", program())
        sim.run()
        self.assertEqual(seen, [0, 0])
        self.assertEqual(sim.trace.of_kind("wait"), [])

    def test_future_generation_is_rejected(self) -> None:
        sim = Simulator()
        barrier = TransactionBarrier(sim, "future", arrivals=1)
        with self.assertRaisesRegex(ProtocolViolation, "cannot wait for generation 1"):
            barrier.wait(1)

    def test_multiple_arrivals_complete_one_generation(self) -> None:
        sim = Simulator()
        barrier = TransactionBarrier(sim, "shared", arrivals=2)
        woke: list[int] = []

        def waiter():
            yield barrier.wait(0)
            woke.append(sim.now)

        def arrivers():
            yield Sleep(2)
            barrier.arrive()
            yield Sleep(3)
            barrier.arrive()

        sim.spawn("waiter", waiter())
        sim.spawn("arrivers", arrivers())
        sim.run()
        self.assertEqual(woke, [5])

    def test_transaction_errors_are_reported(self) -> None:
        sim = Simulator()
        barrier = TransactionBarrier(sim, "tx", arrivals=1)
        with self.assertRaisesRegex(ProtocolViolation, "positive units"):
            barrier.arrive_expect_tx(0)
        barrier.arrive_expect_tx(2)
        with self.assertRaisesRegex(ProtocolViolation, "exceeds"):
            barrier.complete_tx(3, generation=0)
        with self.assertRaisesRegex(ProtocolViolation, "arrived during generation"):
            barrier.complete_tx(1, generation=1)
        with self.assertRaisesRegex(ProtocolViolation, "exceeds the expected arrival"):
            barrier.arrive()


class AsyncGroupTests(unittest.TestCase):
    def test_wait_group_waits_for_older_groups_even_if_newer_finishes_first(self) -> None:
        sim = Simulator()
        tracker = AsyncGroupTracker(sim, "mma", category="mma groups")
        old = DummyJob()
        new = DummyJob()
        resumed: list[int] = []

        def program():
            tracker.commit([old])
            tracker.commit([new])
            # The newer group finishes first, but wait_group(1) protects the
            # older group and must keep waiting until it finishes at t=10.
            sim.schedule(5, new.finish)
            sim.schedule(10, old.finish)
            yield tracker.wait_group(1)
            resumed.append(sim.now)
            sim.schedule(4, new.finish)
            yield tracker.wait_group(0)
            resumed.append(sim.now)

        sim.spawn("issuer", program())
        sim.run()

        self.assertEqual(resumed, [10, 10])
        waits = sim.trace.of_kind("wait")
        self.assertEqual([(span.start, span.end) for span in waits], [(0, 10)])
        self.assertEqual(waits[0].meta["category"], "mma groups")

    def test_negative_wait_group_is_rejected(self) -> None:
        sim = Simulator()
        tracker = AsyncGroupTracker(sim, "copy", category="copy groups")
        with self.assertRaisesRegex(ProtocolViolation, "non-negative"):
            tracker.wait_group(-1)

    def test_empty_commit_is_rejected(self) -> None:
        sim = Simulator()
        tracker = AsyncGroupTracker(sim, "copy", category="copy groups")
        with self.assertRaisesRegex(ProtocolViolation, "empty group"):
            tracker.commit([])


class TileSlotTests(unittest.TestCase):
    def test_lifecycle_returns_slot_to_empty(self) -> None:
        sim = Simulator()
        slot = TileSlot(sim, "slot", 0)
        slot.begin_load("producer")
        self.assertTrue(slot.loading)
        slot.finish_load("producer")
        self.assertTrue(slot.full)

        lease = slot.acquire_lease("consumer")
        slot.begin_read("consumer")
        slot.end_read("consumer")
        lease.release()
        self.assertFalse(slot.full)
        self.assertEqual(slot.load_count, 1)
        self.assertEqual(slot.read_count, 1)

    def test_reading_an_empty_or_loading_slot_is_rejected(self) -> None:
        sim = Simulator()
        slot = TileSlot(sim, "slot", 0)
        with self.assertRaisesRegex(ProtocolViolation, "while it is empty"):
            slot.acquire_lease("consumer")
        slot.begin_load("producer")
        with self.assertRaisesRegex(ProtocolViolation, "still in flight"):
            slot.acquire_lease("consumer")

    def test_overwrite_before_all_consumers_release_is_rejected(self) -> None:
        sim = Simulator()
        slot = TileSlot(sim, "slot", 0)
        slot.begin_load("producer")
        slot.finish_load("producer")
        first = slot.acquire_lease("first")
        second = slot.acquire_lease("second")
        first.release()
        self.assertTrue(slot.full)
        with self.assertRaisesRegex(ProtocolViolation, "attempted to overwrite"):
            slot.begin_load("producer")
        second.release()
        self.assertFalse(slot.full)

    def test_early_release_while_compute_is_reading_is_rejected(self) -> None:
        sim = Simulator()
        slot = TileSlot(sim, "slot", 0)
        slot.begin_load("producer")
        slot.finish_load("producer")
        lease = slot.acquire_lease("consumer")
        slot.begin_read("consumer")
        with self.assertRaisesRegex(ProtocolViolation, "still reading"):
            lease.release()
        # The failed release leaves the lease valid so a later correct
        # release still works.
        slot.end_read("consumer")
        lease.release()
        self.assertFalse(slot.full)

    def test_read_requires_a_lease_and_release_is_not_repeatable(self) -> None:
        sim = Simulator()
        slot = TileSlot(sim, "slot", 0)
        slot.begin_load("producer")
        slot.finish_load("producer")
        with self.assertRaisesRegex(ProtocolViolation, "without holding a lease"):
            slot.begin_read("consumer")
        lease = slot.acquire_lease("consumer")
        lease.release()
        with self.assertRaisesRegex(ProtocolViolation, "twice"):
            lease.release()
        with self.assertRaisesRegex(ProtocolViolation, "no active read"):
            slot.end_read("consumer")

    def test_double_load_completion_is_rejected(self) -> None:
        sim = Simulator()
        slot = TileSlot(sim, "slot", 0)
        with self.assertRaisesRegex(ProtocolViolation, "no load is in flight"):
            slot.finish_load("producer")
        slot.begin_load("producer")
        with self.assertRaisesRegex(ProtocolViolation, "second load"):
            slot.begin_load("producer")


if __name__ == "__main__":
    unittest.main()
