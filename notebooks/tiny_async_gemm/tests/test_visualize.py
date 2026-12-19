from __future__ import annotations

import importlib.util
import unittest

from tiny_async_gemm import run_scenario, sweep

HAS_MATPLOTLIB = importlib.util.find_spec("matplotlib") is not None


@unittest.skipUnless(HAS_MATPLOTLIB, "matplotlib is optional and not installed")
class TimelinePlotTests(unittest.TestCase):
    def test_timeline_plot_contains_engine_and_wait_rows(self) -> None:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        from tiny_async_gemm.visualize import plot_timeline

        result = run_scenario("warp_specialized", stages=8)
        fig, ax = plot_timeline(result)
        labels = [tick.get_text() for tick in ax.get_yticklabels()]
        self.assertIn("Load: bus + latency", labels)
        self.assertIn("Tensor compute", labels)
        self.assertIn("wait: empty buffer", labels)
        self.assertIn("wait: full buffer", labels)
        self.assertEqual(ax.get_xlim(), (0, result.makespan))
        plt.close(fig)

    def test_can_draw_onto_existing_axes(self) -> None:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        from tiny_async_gemm.visualize import plot_timeline

        result = run_scenario("synchronous", k_tiles=4)
        fig, ax = plt.subplots(figsize=(6, 3))
        returned_fig, returned_ax = plot_timeline(result, ax=ax, title="custom")
        self.assertIs(returned_fig, fig)
        self.assertIs(returned_ax, ax)
        self.assertEqual(ax.get_title(), "custom")
        plt.close(fig)

    def test_sweep_plot_draws_series(self) -> None:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        from tiny_async_gemm.visualize import plot_sweep

        results = sweep("warp_specialized", "stages", [2, 4])
        fig, ax = plot_sweep(
            [("stages", results, "o")],
            [2, 4],
            metric="compute_utilization",
            scale=100,
            xlabel="ring stages",
            ylabel="compute utilization (%)",
            title="sweep",
        )
        self.assertEqual(ax.get_title(), "sweep")
        self.assertEqual(len(ax.lines), 1)
        plt.close(fig)


if __name__ == "__main__":
    unittest.main()
