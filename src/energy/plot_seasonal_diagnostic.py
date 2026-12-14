from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_decomposition(consumption: pd.DataFrame, components: dict[str, pd.DataFrame],
                       daily: pd.DataFrame, weekly: pd.DataFrame, meters: list[str],
                       output_directory: Path) -> None:

    fig, axes = plt.subplots(len(meters), 3, figsize=(15, 2.4 * len(meters)),
                             squeeze=False, layout="constrained")
    hours = np.arange(168)
    for row, meter in enumerate(meters):
        ax = axes[row, 0]
        ax.plot(consumption[meter].resample("D").mean(), lw=0.8, label="Daily means")
        ax.plot(components["trend"][meter].resample("D").mean(), lw=1.6, label="Trend")
        ax.set_ylabel("kWh / hour")
        ax.set_title(meter, loc="left", fontsize=9)
        ax.tick_params(axis="x", labelrotation=25)

        ax = axes[row, 1]
        repeated = np.tile(daily[meter].to_numpy(), 7)
        ax.plot(hours, repeated, ls="--", label="Daily profile")
        ax.plot(hours, repeated + weekly[meter].to_numpy(), label="Daily + weekly")
        ax.set_xticks(np.arange(0, 168, 24), ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
        ax.axhline(0, color="grey", lw=0.7)

        ax = axes[row, 2]
        ax.plot(components["residual"][meter].resample("D").mean(), lw=0.8)
        ax.axhline(0, color="grey", lw=0.7)
        ax.tick_params(axis="x", labelrotation=25)

        for ax in axes[row]:
            ax.grid(alpha=0.2)

    axes[0, 0].set_title("Annual evolution and trend")
    axes[0, 1].set_title("Estimated seasonal profiles")
    axes[0, 2].set_title("Residuals (daily means)")
    axes[0, 0].legend(fontsize=8)
    axes[0, 1].legend(fontsize=8)
    fig.savefig(output_directory / "decomposition.png", dpi=300)
    plt.close(fig)


def plot_explained_variance(statistics: pd.DataFrame, output_directory: Path) -> None:

    sites = sorted(statistics["site_id"].unique())
    columns = ["trend_fraction", "daily_increment", "weekly_increment", "residual_fraction"]
    titles = ["Trend", "Daily increment", "Weekly increment", "Unexplained fraction"]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
    for ax, column, title in zip(axes.flat, columns, titles):
        values = [statistics.loc[statistics["site_id"] == site, column] for site in sites]
        ax.boxplot(values)
        ax.set_xticks(range(1, len(sites) + 1), sites)
        ax.set_title(title)
        ax.set_ylim(-0.02, 1.02)
        ax.set_ylabel("Fraction of observed variance")
        ax.grid(axis="y", alpha=0.2)
    fig.suptitle("Sequential reduction in residual sum of squares")
    fig.savefig(output_directory / "explained_variance.png", dpi=300)
    plt.close(fig)
