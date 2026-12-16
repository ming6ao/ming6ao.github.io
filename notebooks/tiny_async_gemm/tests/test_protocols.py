from __future__ import annotations

import unittest

from tiny_async_gemm import (
    DeadlockError,
    MachineConfig,
    ProtocolViolation,
    SCENARIO_NAMES,
    run_scenario,
    sweep,
)
from tiny_async_gemm.config import make_spec


class ScenarioInvariantTests(unittest.TestCase):
    def test_all_scenarios_complete_expected_work_without_hazards(self) -> None:
        for name in SCENARIO_NAMES:
            with self.subTest(scenario=name):
                result = run_scenario(name)
                metrics = result.metrics
                spec = result.spec
                config = result.machine

                self.assertGreater(metrics.makespan, 0)
                self.assertEqual(metrics.tiles_computed, spec.tiles)
                self.assertEqual(metrics.tiles_stored, spec.tiles)
                self.assertEqual(metrics.mma_jobs, spec.tiles * spec.k_tiles)
                self.assertEqual(metrics.load_jobs, spec.tiles * spec.k_tiles)
                self.assertEqual(metrics.epilogue_jobs, spec.tiles)

                self.assertEqual(
                    metrics.compute_busy, metrics.mma_jobs * config.mma_ticks
                )
                self.assertEqual(
                    metrics.load_busy, metrics.load_jobs * config.load_ticks_per_unit
                )
                self.assertEqual(
                    metrics.epilogue_busy,
                    metrics.epilogue_jobs * config.epilogue_ticks,
                )
                for utilization in (
                    metrics.compute_utilization,
                    metrics.load_utilization,
                    metrics.epilogue_utilization,
                ):
                    self.assertGreaterEqual(utilization, 0.0)
                    self.assertLessEqual(utilization, 1.0)

                self.assertIsNotNone(metrics.first_compute_start)
                self.assertIsNotNone(metrics.last_compute_end)
                self.assertLessEqual(
                    metrics.last_compute_end, metrics.makespan
                )

    def test_run_is_deterministic(self) -> None:
        first = run_scenario("ping_pong")
        second = run_scenario("ping_pong")

        def signature(result):
            return [
                (
                    span.kind,
                    span.label,
                    span.start,
                    span.end,
                    span.meta.get("category"),
                    span.meta.get("agent"),
                )
                for span in result.trace.spans
            ]

        self.assertEqual(first.makespan, second.makespan)
        self.assertEqual(signature(first), signature(second))
        self.assertEqual(first.metrics.stall_ticks, second.metrics.stall_ticks)

    def test_wait_spans_exclude_scheduler_waits_from_stall_summary(self) -> None:
        result = run_scenario("persistent")
        wait_spans = result.trace.of_kind("wait")
        self.assertTrue(
            any(span.meta["category"] == "scheduler" for span in wait_spans)
        )
        self.assertNotIn("scheduler", result.metrics.stall_ticks)
        self.assertIn("empty buffer", result.metrics.stall_ticks)


class PipelineComparisonTests(unittest.TestCase):
    def test_stage_sweep_improves_or_preserves_makespan(self) -> None:
        for scenario in ("cp_async", "warp_specialized"):
            with self.subTest(scenario=scenario):
                results = sweep(scenario, "stages", list(range(1, 9)))
                makespans = [result.makespan for result in results]
                self.assertEqual(makespans, sorted(makespans, reverse=True))
                self.assertLess(makespans[-1], makespans[0])
                self.assertGreater(
                    results[-1].metrics.compute_utilization,
                    results[0].metrics.compute_utilization,
                )

    def test_deeper_pipeline_hides_more_load_latency(self) -> None:
        shallow = run_scenario("warp_specialized", stages=1)
        deep = run_scenario("warp_specialized", stages=8)
        self.assertLess(deep.makespan, shallow.makespan)
        self.assertLess(
            deep.metrics.stall_ticks["full buffer"],
            shallow.metrics.stall_ticks["full buffer"],
        )

    def test_tma_specialization_beats_worker_issued_copies(self) -> None:
        cp_async = run_scenario("cp_async", stages=8)
        tma = run_scenario("warp_specialized", stages=8)
        self.assertLess(tma.makespan, cp_async.makespan)
        self.assertGreater(
            tma.metrics.compute_utilization,
            cp_async.metrics.compute_utilization,
        )

    def test_allowing_two_mma_groups_in_flight_hides_issue_bubbles(self) -> None:
        serialized = run_scenario(
            "warp_specialized", stages=8, max_pending_mma_groups=1
        )
        overlapped = run_scenario(
            "warp_specialized", stages=8, max_pending_mma_groups=2
        )
        self.assertLess(overlapped.makespan, serialized.makespan)
        self.assertGreater(
            overlapped.metrics.compute_utilization,
            serialized.metrics.compute_utilization,
        )

    def test_second_consumer_overlaps_epilogue_with_compute(self) -> None:
        one_stream = run_scenario("ping_pong", streams=1)
        two_streams = run_scenario("ping_pong", streams=2)
        self.assertLess(two_streams.makespan, one_stream.makespan)
        self.assertGreater(
            two_streams.metrics.compute_utilization,
            one_stream.metrics.compute_utilization,
        )

    def test_overlap_advantage_grows_with_longer_epilogue(self) -> None:
        machines = [
            MachineConfig(epilogue_ticks=ticks) for ticks in (0, 160, 320)
        ]
        gaps: list[int] = []
        for machine in machines:
            one = run_scenario("ping_pong", streams=1, machine=machine)
            two = run_scenario("ping_pong", streams=2, machine=machine)
            gaps.append(one.makespan - two.makespan)
        self.assertLess(gaps[0], gaps[1])
        self.assertLess(gaps[1], gaps[2])

    def test_persistent_pipeline_amortizes_launch_and_prologue(self) -> None:
        persistent = run_scenario("persistent")
        nonpersistent = run_scenario("nonpersistent")
        self.assertLess(persistent.makespan, nonpersistent.makespan)
        self.assertGreater(
            persistent.metrics.compute_utilization,
            nonpersistent.metrics.compute_utilization,
        )

    def test_zero_epilogue_time_skips_store_jobs(self) -> None:
        result = run_scenario(
            "warp_specialized",
            machine=MachineConfig(epilogue_ticks=0),
        )
        self.assertEqual(result.metrics.epilogue_jobs, 0)
        self.assertEqual(result.metrics.tiles_stored, 0)
        self.assertEqual(result.metrics.tiles_computed, 1)

    def test_sweep_supports_machine_parameters(self) -> None:
        results = sweep(
            "warp_specialized", "epilogue_ticks", [0, 80], stages=8
        )
        self.assertEqual([result.machine.epilogue_ticks for result in results], [0, 80])
        self.assertLess(results[0].makespan, results[1].makespan)


class FaultInjectionTests(unittest.TestCase):
    def test_early_release_is_caught_by_slot_ownership(self) -> None:
        with self.assertRaisesRegex(ProtocolViolation, "still reading it"):
            run_scenario("warp_specialized", fault="early_release")

    def test_missing_release_deadlocks_and_names_the_blocked_producer(self) -> None:
        with self.assertRaises(DeadlockError) as raised:
            run_scenario("warp_specialized", fault="missing_release")
        message = str(raised.exception)
        self.assertIn("s0.producer waits for s0.empty[0]", message)
        self.assertIn("no runnable events remain", message)

    def test_waiting_for_a_future_generation_is_rejected(self) -> None:
        with self.assertRaisesRegex(ProtocolViolation, "cannot wait for generation 1"):
            run_scenario("warp_specialized", fault="future_phase")

    def test_stale_generation_wait_reads_an_unready_slot(self) -> None:
        with self.assertRaisesRegex(ProtocolViolation, "load is still in flight"):
            run_scenario("warp_specialized", fault="stale_phase")


class ConfigurationTests(unittest.TestCase):
    def test_unknown_scenario_and_parameter_are_rejected(self) -> None:
        with self.assertRaisesRegex(KeyError, "unknown scenario"):
            run_scenario("does_not_exist")
        with self.assertRaisesRegex(TypeError, "unknown scenario parameter"):
            run_scenario("warp_specialized", not_a_parameter=1)

    def test_invalid_combinations_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "exactly one buffer"):
            make_spec("synchronous", stages=2)
        with self.assertRaisesRegex(ValueError, "tiles must be at least streams"):
            make_spec("ping_pong", tiles=1, streams=2)
        with self.assertRaisesRegex(ValueError, "only available for the TMA"):
            make_spec("cp_async", fault="early_release")
        with self.assertRaisesRegex(ValueError, "must be positive"):
            MachineConfig(mma_ticks=0)

    def test_unknown_sweep_parameter_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "unknown sweep parameter"):
            sweep("warp_specialized", "not_real", [1, 2])


if __name__ == "__main__":
    unittest.main()
