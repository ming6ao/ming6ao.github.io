"""Static timeline plots for notebook experiments."""

from __future__ import annotations

from typing import Iterable

from .results import RunResult


_WAIT_ORDER = (
    "empty buffer",
    "full buffer",
    "mma groups",
    "copy groups",
    "load",
    "compute",
    "epilogue",
)


def _wait_categories(result: RunResult) -> list[str]:
    present = {
        str(span.meta.get("category", span.label))
        for span in result.trace.of_kind("wait")
        if span.meta.get("category", span.label) != "scheduler"
    }
    ordered = [category for category in _WAIT_ORDER if category in present]
    ordered.extend(sorted(present - set(ordered)))
    return ordered


def plot_timeline(
    result: RunResult,
    *,
    include_waits: bool = True,
    title: str | None = None,
    figsize: tuple[float, float] | None = None,
    ax: object | None = None,
):
    """Plot engines and aggregate agent wait categories over time.

    The load row shows two layers: a pale interval from issue to completion
    (outstanding load latency included) and a solid interval during which the
    shared transfer bus is occupied.
    """
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    makespan = max(1, result.metrics.makespan)
    waits = _wait_categories(result) if include_waits else []

    row_labels: list[str] = ["Load: bus + latency", "Tensor compute", "Epilogue"]
    row_labels.extend(f"wait: {category}" for category in waits)

    if figsize is None:
        figsize = (12, max(2.6, 0.48 * len(row_labels) + 1.3))
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure

    height = 0.62

    def segments(kind: str) -> list[tuple[int, int]]:
        return [
            (span.start, max(0, span.end - span.start))
            for span in result.trace.of_kind(kind)
        ]

    # Row 0: outstanding load interval, then occupied bus interval on top.
    outstanding = segments("load")
    if outstanding:
        ax.broken_barh(
            outstanding,
            (0 - height / 2, height),
            facecolors="#9ecae1",
            edgecolors="none",
            alpha=0.55,
        )
    bus = [
        (
            int(span.meta.get("bus_start", span.start)),
            max(
                0,
                int(span.meta.get("bus_end", span.end))
                - int(span.meta.get("bus_start", span.start)),
            ),
        )
        for span in result.trace.of_kind("load")
    ]
    if bus:
        ax.broken_barh(
            bus,
            (0 - height / 2, height),
            facecolors="#1f77b4",
            edgecolors="none",
        )

    compute = segments("compute")
    if compute:
        ax.broken_barh(
            compute,
            (1 - height / 2, height),
            facecolors="#2ca02c",
            edgecolors="none",
        )
    epilogue = segments("epilogue")
    if epilogue:
        ax.broken_barh(
            epilogue,
            (2 - height / 2, height),
            facecolors="#ff7f0e",
            edgecolors="none",
        )

    for row, category in enumerate(waits, start=3):
        spans = [
            (span.start, max(0, span.end - span.start))
            for span in result.trace.of_kind("wait")
            if span.meta.get("category", span.label) == category
        ]
        # Aggregate wait intervals by category. Intervals from parallel agents
        # may overlap; that is acceptable for a compact stall overview.
        ax.broken_barh(
            spans,
            (row - height / 2, height),
            facecolors="#7f7f7f",
            edgecolors="none",
            alpha=0.8,
        )

    ax.set_yticks(range(len(row_labels)))
    ax.set_yticklabels(row_labels)
    ax.invert_yaxis()
    ax.set_xlim(0, makespan)
    ax.set_xlabel("abstract simulator ticks")
    ax.set_title(title or f"{result.scenario} pipeline timeline")
    ax.grid(axis="x", color="#dddddd", linewidth=0.8)
    ax.set_axisbelow(True)

    legend_handles: Iterable[Patch] = (
        Patch(facecolor="#9ecae1", alpha=0.55, label="load outstanding"),
        Patch(facecolor="#1f77b4", label="load bus busy"),
        Patch(facecolor="#2ca02c", label="tensor compute"),
        Patch(facecolor="#ff7f0e", label="epilogue"),
    )
    if any(span.kind in {"load", "compute", "epilogue"} for span in result.trace.spans):
        fig.legend(
            handles=list(legend_handles),
            loc="lower center",
            bbox_to_anchor=(0.5, 0.0),
            ncol=4,
            frameon=False,
            fontsize=8,
        )
        fig.tight_layout(rect=(0, 0.07, 1, 1))
    else:
        fig.tight_layout()
    return fig, ax


def plot_sweep(
    series: Iterable[tuple[str | None, Iterable[RunResult], str]],
    x_values: Iterable[float],
    *,
    metric: str,
    scale: float = 1.0,
    xlabel: str,
    ylabel: str,
    title: str,
    figsize: tuple[float, float] = (7.5, 3.2),
):
    """Plot one metric across a sweep for one or more result series."""
    import matplotlib.pyplot as plt

    x_values = list(x_values)
    fig, ax = plt.subplots(figsize=figsize)
    has_label = False
    for label, results, marker in series:
        values = [scale * getattr(result.metrics, metric) for result in results]
        ax.plot(x_values, values, marker=marker, label=label)
        has_label = has_label or label is not None
    ax.set(xlabel=xlabel, ylabel=ylabel, title=title)
    ax.grid(alpha=0.3)
    if has_label:
        ax.legend()
    return fig, ax
