from __future__ import annotations

import unittest

from tiny_async_gemm.core import Latch, Simulator, Sleep, WaitSet
from tiny_async_gemm.errors import DeadlockError, SimulationError


class CoreTests(unittest.TestCase):
    def test_sleep_advances_deterministic_clock(self) -> None:
        sim = Simulator()
        seen: list[int] = []

        def program():
            seen.append(sim.now)
            yield Sleep(10)
            seen.append(sim.now)
            yield Sleep(5)
            seen.append(sim.now)

        agent = sim.spawn("sleeper", program())
        sim.run()
        self.assertEqual(seen, [0, 10, 15])
        self.assertEqual(agent.finish_time, 15)

    def test_wait_set_wakes_and_records_wait_span(self) -> None:
        sim = Simulator()
        waits = WaitSet(sim, "flag")
        ready = {"value": False}
        resumed: list[int] = []

        def waiter():
            yield waits.wait(
                lambda: ready["value"], reason="flag to turn on", category="flag"
            )
            resumed.append(sim.now)

        def setter():
            yield Sleep(7)
            ready["value"] = True
            waits.notify()

        sim.spawn("waiter", waiter())
        sim.spawn("setter", setter())
        sim.run()

        self.assertEqual(resumed, [7])
        waits_spans = sim.trace.of_kind("wait")
        self.assertEqual(len(waits_spans), 1)
        self.assertEqual((waits_spans[0].start, waits_spans[0].end), (0, 7))
        self.assertEqual(waits_spans[0].meta["category"], "flag")

    def test_immediate_wait_does_not_suspend(self) -> None:
        sim = Simulator()
        waits = WaitSet(sim, "already")
        observed: list[int] = []

        def program():
            yield waits.wait(lambda: True, reason="never blocks", category="unused")
            observed.append(sim.now)

        sim.spawn("runner", program())
        sim.run()
        self.assertEqual(observed, [0])
        self.assertEqual(sim.trace.of_kind("wait"), [])

    def test_deadlock_names_blocked_agent_and_reason(self) -> None:
        sim = Simulator()
        waits = WaitSet(sim, "never")

        def blocked():
            yield waits.wait(lambda: False, reason="a condition that never changes")

        sim.spawn("stuck-agent", blocked())
        with self.assertRaises(DeadlockError) as raised:
            sim.run()
        message = str(raised.exception)
        self.assertIn("deadlock", message)
        self.assertIn("stuck-agent waits for a condition that never changes", message)

    def test_latch_wakes_after_all_participants_finish(self) -> None:
        sim = Simulator()
        latch = Latch(sim, 2, "workers")
        wake_time: list[int] = []

        def member(delay: int):
            yield Sleep(delay)

        first = sim.spawn("first", member(3))
        second = sim.spawn("second", member(8))
        first.add_done_callback(lambda _agent: latch.done())
        second.add_done_callback(lambda _agent: latch.done())

        def coordinator():
            yield latch.wait()
            wake_time.append(sim.now)

        sim.spawn("coordinator", coordinator())
        sim.run()
        self.assertEqual(wake_time, [8])

    def test_event_limit_stops_zero_time_livelock(self) -> None:
        sim = Simulator(max_events=25)

        def spinner():
            while True:
                yield Sleep(0)

        sim.spawn("spinner", spinner())
        with self.assertRaisesRegex(SimulationError, "event limit"):
            sim.run()


if __name__ == "__main__":
    unittest.main()
