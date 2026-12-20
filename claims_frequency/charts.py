"""Matplotlib charts for the notebook. Each function returns a figure.

One colour per thing, the same in every chart: grey bars are what actually
happened, blue is the GLM, orange is gradient boosting.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

BLUE, ORANGE = "#257de0", "#f47230"
GREY = "#9c9c9c"  # actual outcomes and reference lines
TEXT = "#333333"
GRID = "#e6e6e6"

MODEL_STYLES = {
    # column name: (legend label, colour, marker)
    "glm": ("Poisson GLM, predicted", BLUE, "o"),
    "boosting": ("Gradient boosting, predicted", ORANGE, "D"),
}
ACTUAL_LABEL = "Actual (test set)"
Y_LABEL = "Claims per policy-year"

FACTOR_TITLES = {
    "driver_age_band": "Driver age (years)",
    "vehicle_age_band": "Vehicle age (years)",
    "bonus_malus_band": "Bonus-malus coefficient",
    "vehicle_power_band": "Vehicle power (class)",
    "area": "Area (A = least dense, F = most dense)",
}


def use_report_style() -> None:
    """White background, sans-serif text, light solid gridlines."""
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "font.family": "sans-serif",
            "font.size": 10,
            "text.color": TEXT,
            "axes.labelcolor": TEXT,
            "axes.edgecolor": "#bdbdbd",
            "xtick.color": TEXT,
            "ytick.color": TEXT,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": False,
            "legend.frameon": False,
        }
    )


def _light_grid(ax, axis: str = "y") -> None:
    ax.grid(axis=axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def _draw_segments(ax, table: pd.DataFrame, models: list[str], labels: list[str]) -> None:
    """Grey bars for actual frequency, coloured markers for each model."""
    x = np.arange(len(table))
    ax.bar(x, table["actual"], width=0.5, color=GREY, label=ACTUAL_LABEL, zorder=2)
    # Thin whisker: the range chance alone could move the actual figure.
    whisker = table["actual"] * table["noise"].clip(upper=1.0)
    ax.errorbar(
        x, table["actual"], yerr=whisker, fmt="none",
        ecolor="#5c5c5c", elinewidth=1, capsize=2, zorder=3,
    )
    # Nudge the two markers apart so one never hides the other.
    offsets = np.linspace(-0.12, 0.12, len(models)) if len(models) > 1 else [0.0]
    for offset, model in zip(offsets, models):
        label, colour, marker = MODEL_STYLES[model]
        ax.plot(
            x + offset, table[model], linestyle="none", marker=marker, markersize=8,
            color=colour, markeredgecolor="white", markeredgewidth=1.2,
            label=label, zorder=4,
        )
    ax.set_xticks(x, labels)
    _light_grid(ax)


def _top_of(table: pd.DataFrame, models: list[str]) -> float:
    """Highest thing drawn for this table: a whisker tip or a model marker."""
    whisker_tips = table["actual"] * (1 + table["noise"].clip(upper=1.0))
    return float(max(whisker_tips.max(), table[models].max().max()))


def _legend_actual_first(ax) -> tuple[list, list]:
    """Legend entries with the actual bars listed before the models."""
    handles, labels = ax.get_legend_handles_labels()
    order = sorted(range(len(labels)), key=lambda i: labels[i] != ACTUAL_LABEL)
    return [handles[i] for i in order], [labels[i] for i in order]


def segment_chart(
    table: pd.DataFrame, x_label: str, title: str, models: list[str] | None = None
):
    """Actual versus predicted frequency for each segment of one factor.

    `table` comes from metrics.frequency_by_segment with a single factor.
    """
    models = models or list(MODEL_STYLES)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    _draw_segments(ax, table, models, [str(level) for level in table.index])
    ax.set_xlabel(x_label)
    ax.set_ylabel(Y_LABEL)
    ax.set_title(title)
    ax.set_ylim(0, _top_of(table, models) * 1.06)
    ax.legend(*_legend_actual_first(ax), loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3)
    fig.tight_layout()
    return fig


def interaction_chart(
    table: pd.DataFrame,
    panel_titles: dict,
    x_label: str,
    title: str,
    models: list[str] | None = None,
):
    """Actual versus predicted for two factors at once, one panel per level
    of the first factor and the second factor along the x-axis.

    `table` comes from metrics.frequency_by_segment with two factors.
    """
    models = models or list(MODEL_STYLES)
    panels = [level for level in table.index.get_level_values(0).unique()]
    fig, axes = plt.subplots(1, len(panels), figsize=(4.4 * len(panels), 4.4), sharey=True)
    for ax, panel in zip(np.atleast_1d(axes), panels):
        part = table.loc[panel]
        _draw_segments(ax, part, models, [str(level) for level in part.index])
        ax.set_title(panel_titles.get(panel, str(panel)), fontweight="normal", fontsize=10)
        ax.set_xlabel(x_label)
    first = np.atleast_1d(axes)[0]
    first.set_ylabel(Y_LABEL)
    first.set_ylim(0, _top_of(table, models) * 1.06)  # shared by every panel
    fig.suptitle(title, x=0.01, ha="left", fontsize=11, fontweight="bold")
    fig.legend(*_legend_actual_first(first), loc="lower center", ncol=3)
    fig.tight_layout(rect=(0, 0.07, 1, 0.97))
    return fig


def lift_chart(lift_tables: dict[str, pd.DataFrame], portfolio_frequency: float):
    """One panel per model: actual (bars) and predicted (line) frequency in
    ten equal-exposure groups, sorted by that model's own prediction."""
    fig, axes = plt.subplots(1, len(lift_tables), figsize=(4.6 * len(lift_tables), 4.4), sharey=True)
    for ax, (model, table) in zip(np.atleast_1d(axes), lift_tables.items()):
        label, colour, marker = MODEL_STYLES[model]
        x = table.index.to_numpy()
        ax.bar(x, table["actual"], width=0.5, color=GREY, label=ACTUAL_LABEL, zorder=2)
        ax.plot(
            x, table["predicted"], color=colour, linewidth=2, marker=marker, markersize=6,
            markeredgecolor="white", markeredgewidth=1, label="Predicted", zorder=4,
        )
        ax.axhline(portfolio_frequency, color="#5c5c5c", linewidth=1.5, linestyle=(0, (6, 4)), zorder=3)
        ax.annotate(
            f"Whole book {portfolio_frequency:.3f}", xy=(1.6, portfolio_frequency),
            xytext=(0, 5), textcoords="offset points", fontsize=9, color=TEXT,
        )
        # Label only the two ends: the gap between them is the point.
        for group in (x[0], x[-1]):
            value = table.loc[group, "actual"]
            anchor = max(value, table.loc[group, "predicted"])  # clear of the marker
            ax.annotate(
                f"{value:.3f}", xy=(group, anchor), xytext=(0, 8),
                textcoords="offset points", ha="center", fontsize=9, color=TEXT,
            )
        ax.set_xticks(x)
        ax.set_xlabel("Group (1 = lowest predicted risk, 10 = highest)")
        ax.set_title(label.split(",")[0], fontweight="normal", fontsize=10)
        _light_grid(ax)
        ax.legend(*_legend_actual_first(ax), loc="upper left")
    np.atleast_1d(axes)[0].set_ylabel(Y_LABEL)
    top = max(table["actual"].max() for table in lift_tables.values())
    np.atleast_1d(axes)[0].set_ylim(0, top * 1.15)
    fig.suptitle(
        "Lift chart: does actual frequency rise with predicted risk?",
        x=0.01, ha="left", fontsize=11, fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    return fig


def relativities_chart(relativities: pd.DataFrame):
    """The GLM rating table as a picture: one dot per band, with its 95%
    confidence interval, on a multiplicative (log) scale around 1.00."""
    factors = list(relativities["factor"].unique())
    sizes = [int((relativities["factor"] == factor).sum()) for factor in factors]
    fig, axes = plt.subplots(
        len(factors), 1, figsize=(7.5, 0.28 * sum(sizes) + 0.7 * len(factors) + 0.8),
        sharex=True, gridspec_kw={"height_ratios": sizes},
    )
    for ax, factor in zip(axes, factors):
        part = relativities[relativities["factor"] == factor].iloc[::-1]  # first band on top
        y = np.arange(len(part))
        ax.axvline(1.0, color="#5c5c5c", linewidth=1.5, linestyle=(0, (6, 4)), zorder=1)
        ax.hlines(y, part["low"], part["high"], color=BLUE, linewidth=2, zorder=2)
        ax.plot(
            part["relativity"], y, linestyle="none", marker="o", markersize=8,
            color=BLUE, markeredgecolor="white", markeredgewidth=1.2, zorder=3,
        )
        tick_labels = [
            f"{level}  (base)" if is_base else str(level)
            for level, is_base in zip(part["level"], part["base"])
        ]
        ax.set_yticks(y, tick_labels)
        ax.set_ylim(-0.6, len(part) - 0.4)
        ax.set_title(FACTOR_TITLES.get(factor, factor), fontweight="normal", fontsize=10)
        _light_grid(ax, axis="x")
        # Label only the band furthest from 1.00 in each factor, and only
        # when it is a big effect (more than 25% either way).
        furthest = part.iloc[np.argmax(np.abs(np.log(part["relativity"].to_numpy())))]
        if abs(np.log(furthest["relativity"])) > np.log(1.25):
            row = list(part["level"]).index(furthest["level"])
            ax.annotate(
                f"{furthest['relativity']:.2f}x", xy=(furthest["high"], row), xytext=(6, 0),
                textcoords="offset points", va="center", fontsize=9, color=TEXT,
            )
    axes[-1].set_xscale("log")
    ticks = [0.5, 0.75, 1, 1.5, 2, 3, 4, 6]
    axes[-1].xaxis.set_major_locator(FixedLocator(ticks))
    axes[-1].xaxis.set_minor_locator(NullLocator())
    axes[-1].xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}x"))
    axes[-1].set_xlim(0.45, 8)
    axes[-1].set_xlabel("Relativity: claim frequency as a multiple of the base band (log scale)")
    fig.suptitle(
        "GLM relativities with 95% confidence intervals",
        x=0.01, ha="left", fontsize=11, fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    return fig
