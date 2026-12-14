from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_autocorrelation(acf: pd.DataFrame, metadata: pd.DataFrame, output_directory: Path) -> None:

    fig, ax = plt.subplots(figsize=(11, 5), layout="constrained")
    for site, group in metadata.groupby("site_id", sort=True):
        ax.plot(acf.index, acf[group.index].median(axis=1), label=site)

    ax.axhline(0, color="black", linewidth=0.8)
    for lag in [24, 168]:
        ax.axvline(lag, color="gray", linestyle="--", linewidth=1)
    ax.set(xlabel="Lag (hours)", ylabel="Median autocorrelation", title="Autocorrelation by site")
    ax.set_xticks(np.arange(0, acf.index.max()+1, 24))
    ax.tick_params(axis="x", labelrotation=45)
    ax.legend()
    ax.grid(alpha=0.2)
    fig.savefig(output_directory / "autocorrelation.png", dpi=300)
    plt.close(fig)


def plot_periodogram(spectrum: pd.DataFrame, metadata: pd.DataFrame, output_directory: Path) -> None:

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
    frequencies = 24 * spectrum.index.to_numpy()
    for site, group in metadata.groupby("site_id", sort=True):
        median = spectrum[group.index].median(axis=1).to_numpy()
        for ax in axes:
            ax.plot(frequencies[1:], np.maximum(median[1:], np.finfo(float).tiny), label=site)

    for ax, limit in zip(axes, [4, 0.5]):
        ax.set(xlim=(0, limit), yscale="log", xlabel="Frequency (cycles/day)", ylabel="Median fraction of power per bin")
        for frequency in [1/7, 1]:
            if frequency <= limit:
                ax.axvline(frequency, color="gray", linestyle="--", linewidth=1)
        ax.grid(alpha=0.2)
    axes[0].set_title("Daily cycle and harmonics")
    axes[1].set_title("Low frequencies and weekly cycle")
    axes[0].legend()
    fig.savefig(output_directory / "periodogram.png", dpi=300)
    plt.close(fig)
