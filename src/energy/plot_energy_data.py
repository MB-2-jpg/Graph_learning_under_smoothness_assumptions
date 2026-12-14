from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def plot_consumption(consumption: pd.DataFrame, meters: list[str], output_directory: Path) -> None:

    figure, axes = plt.subplots(len(meters), 2, figsize=(13, 10), squeeze=False)

    for index, meter in enumerate(meters):
        series = consumption[meter]
        daily_mean = series.resample("D").mean()
        first_week = series.iloc[:168]

        axes[index, 0].plot(daily_mean.index, daily_mean, linewidth=0.8)
        axes[index, 1].plot(first_week.index, first_week, linewidth=0.8)
        axes[index, 0].set_ylabel("kWh / hour")
        axes[index, 0].set_title(meter, loc="left", fontsize=9)
        axes[index, 1].set_title(meter, loc="left", fontsize=9)

        for axis in axes[index]:
            axis.tick_params(axis="x", labelrotation=25)
            axis.grid(alpha=0.2)

    axes[0, 0].set_title("Full year (daily means)\n" + meters[0], loc="left", fontsize=10)
    axes[0, 1].set_title("First week (hourly measurements)\n" + meters[0], loc="left", fontsize=10)
    figure.supxlabel("Local calendar time")
    figure.tight_layout()
    figure.savefig(output_directory / "consumption_profiles.png", dpi=300)
    plt.close(figure)


def plot_descriptive_statistics(statistics: pd.DataFrame, output_directory: Path) -> None:

    figure, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    for name, site in statistics.groupby("site_id", sort=True):
        axes[0].scatter(site["mean"], site["std"], label=name, s=22, alpha=0.8)

    axes[0].set_xscale("log")
    axes[0].set_yscale("log")
    axes[0].set_xlabel("Mean consumption (kWh / hour)")
    axes[0].set_ylabel("Standard deviation (kWh / hour)")
    axes[0].legend()

    groups = statistics.groupby("site_id", sort=True)
    axes[1].boxplot([site["cv"].to_numpy() for _, site in groups])
    axes[1].set_xticks(range(1, groups.ngroups + 1), list(groups.groups))
    axes[1].set_ylabel("Coefficient of variation")
    axes[1].set_xlabel("Site")

    for axis in axes:
        axis.grid(alpha=0.2)

    figure.tight_layout()
    figure.savefig(output_directory / "descriptive_statistics.png", dpi=300)
    plt.close(figure)
