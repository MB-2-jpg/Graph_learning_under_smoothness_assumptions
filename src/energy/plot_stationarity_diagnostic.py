from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure


def plot_block_statistics(blocks: pd.DataFrame, output_directory: Path) -> None:

    fig, grid = plt.subplots(2, 2, figsize=(12, 7), layout="constrained",
                             sharex=True, squeeze=False)
    axes: list[Axes] = np.asarray(grid, dtype=object).ravel().tolist()
    for row, series_type in enumerate(("original", "residual")):
        data = blocks.loc[blocks["series_type"] == series_type]
        for col, metric in enumerate(("mean_shift", "std_ratio")):
            ax = axes[2 * row + col]
            for site, group in data.groupby("site_id"):
                median = group.groupby("block")[metric].median()
                ax.plot(median.index.to_numpy(dtype=np.int64), median.to_numpy(dtype=np.float64),
                        marker="o", markersize=3, label=str(site))
            ax.axhline(0 if col == 0 else 1, color="black", linestyle="--", linewidth=0.8)
            ax.set_title(f"{series_type.capitalize()} — {'mean shift' if col == 0 else 'standard deviation ratio'}")
            ax.set_ylabel("Median normalized statistic")
            ax.set_xticks(np.arange(1, 14))
            ax.grid(alpha=0.2)
            if row == 1:
                ax.set_xlabel("Four-week block")
    axes[0].legend(ncol=2, fontsize=8)
    fig.savefig(output_directory / "block_statistics.png", dpi=300)
    plt.close(fig)


def plot_block_correlations(blocks: pd.DataFrame, output_directory: Path) -> None:

    fig, grid = plt.subplots(2, 3, figsize=(13, 7), layout="constrained",
                             sharex=True, sharey=True, squeeze=False)
    axes: list[Axes] = np.asarray(grid, dtype=object).ravel().tolist()
    for row, series_type in enumerate(("original", "residual")):
        data = blocks.loc[blocks["series_type"] == series_type]
        for col, lag in enumerate((1, 24, 168)):
            ax = axes[3 * row + col]
            for site, group in data.groupby("site_id"):
                median = group.groupby("block")[f"corr_{lag}h"].median()
                ax.plot(median.index.to_numpy(dtype=np.int64), median.to_numpy(dtype=np.float64),
                        marker="o", markersize=3, label=str(site))
            ax.set_title(f"{series_type.capitalize()} — lag {lag} h")
            ax.set_xticks(np.arange(1, 14))
            ax.set_ylim(-1.03, 1.03)
            ax.axhline(0, color="black", linewidth=0.8)
            ax.grid(alpha=0.2)
            if row == 1:
                ax.set_xlabel("Four-week block")
            if col == 0:
                ax.set_ylabel("Median lag correlation")
    axes[0].legend(fontsize=8, ncol=2)
    fig.savefig(output_directory / "block_correlations.png", dpi=300)
    plt.close(fig)


def plot_stationarity_tests(tests: pd.DataFrame, output_directory: Path) -> None:

    categories = ["compatible", "nonstationary_evidence", "both_reject", "neither_reject"]
    labels = ["Compatible", "Non-stationarity\nevidence", "Both reject", "Neither rejects"]
    counts = pd.crosstab(tests["outcome"], tests["series_type"]).reindex(categories, fill_value=0)
    ax = counts[["original", "residual"]].plot.bar(figsize=(8, 4), rot=0)
    if not isinstance(ax, Axes):
        raise TypeError("Expected a single Matplotlib Axes for the stationarity tests.")
    fig = ax.get_figure()
    if not isinstance(fig, Figure):
        raise TypeError("Expected a Matplotlib Figure for the stationarity tests.")
    ax.set_xticklabels(labels)
    ax.set_ylabel("Number of meters")
    ax.set_xlabel("")
    ax.set_title("Exploratory ADF / KPSS — daily means")
    ax.legend(title="Series")
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(output_directory / "stationarity_tests.png", dpi=300)
    plt.close(fig)
