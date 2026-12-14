from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.image import AxesImage


def plot_correlations(matrices: dict[str, pd.DataFrame], metadata: pd.DataFrame,
                      output_directory: Path) -> None:

    ordered = metadata.sort_values("site_id", kind="stable")
    sizes = ordered.groupby("site_id", sort=False).size()
    boundaries = np.r_[0, sizes.cumsum().to_numpy(dtype=np.int64)]
    centers = (boundaries[:-1] + boundaries[1:] - 1) / 2
    labels = [str(site) for site in sizes.index]
    fig, grid = plt.subplots(1, 2, figsize=(11, 5), layout="constrained", squeeze=False)
    axes: list[Axes] = np.asarray(grid, dtype=object).ravel().tolist()
    images: list[AxesImage] = []
    for ax, (name, matrix) in zip(axes, matrices.items()):
        values = matrix.loc[ordered.index, ordered.index].to_numpy(dtype=np.float64)
        images.append(ax.imshow(values, cmap="coolwarm", vmin=-1, vmax=1))
        ax.set_title(name.capitalize())
        ax.set_xticks(centers, labels, rotation=45, ha="right")
        ax.set_yticks(centers, labels)
        for boundary in boundaries[1:-1]:
            ax.axhline(float(boundary) - .5, color="black", linewidth=.5)
            ax.axvline(float(boundary) - .5, color="black", linewidth=.5)
    fig.colorbar(images[-1], ax=axes, label="Pearson correlation", shrink=.8)
    fig.savefig(output_directory / "correlations.png", dpi=300)
    plt.close(fig)


def plot_pair_statistics(pairs: pd.DataFrame, output_directory: Path) -> None:

    fig, grid = plt.subplots(1, 2, figsize=(10, 4), sharey=True,
                             layout="constrained", squeeze=False)
    axes: list[Axes] = np.asarray(grid, dtype=object).ravel().tolist()
    for ax, (name, group) in zip(axes, pairs.groupby("series_type", sort=False)):
        values = [group.loc[group["same_site"] == flag, "correlation"].dropna().to_numpy(dtype=np.float64)
                  for flag in (True, False)]
        ax.boxplot(values)
        ax.set_xticks([1, 2], ["Within site", "Between sites"])
        ax.set_title(str(name).capitalize())
        ax.set_ylim(-1.05, 1.05)
        ax.axhline(0, color="black", linewidth=.7)
        ax.grid(axis="y", alpha=.25)
    axes[0].set_ylabel("Pearson correlation")
    fig.savefig(output_directory / "correlations_by_site.png", dpi=300)
    plt.close(fig)


def plot_pca(variance: pd.DataFrame, output_directory: Path) -> None:

    fig, grid = plt.subplots(1, 2, figsize=(10, 4), layout="constrained", squeeze=False)
    axes: list[Axes] = np.asarray(grid, dtype=object).ravel().tolist()
    for name, group in variance.groupby("series_type", sort=False):
        components = group["component"].to_numpy(dtype=np.int64)
        axes[0].plot(components, group["variance_fraction"].to_numpy(dtype=np.float64),
                     label=str(name).capitalize())
        axes[1].plot(components, group["cumulative_fraction"].to_numpy(dtype=np.float64),
                     label=str(name).capitalize())
    axes[0].set_title("Explained variance")
    axes[1].set_title("Cumulative explained variance")
    axes[1].axhline(.8, color="grey", linestyle="--")
    axes[1].set_ylim(0, 1.02)
    for ax in axes:
        ax.set_xlabel("Principal component")
        ax.set_ylabel("Fraction of variance")
        ax.legend()
        ax.grid(alpha=.25)
    fig.savefig(output_directory / "pca.png", dpi=300)
    plt.close(fig)


def plot_cross_correlations(correlations: pd.DataFrame, output_directory: Path) -> None:

    sites = [str(site) for site in correlations["site_id"].drop_duplicates()]
    fig, grid = plt.subplots(len(sites), 1, figsize=(10, 2.4 * len(sites)),
                             sharex=True, sharey=True, layout="constrained", squeeze=False)
    axes: list[Axes] = np.asarray(grid, dtype=object).ravel().tolist()
    for ax, site in zip(axes, sites):
        group = correlations[correlations["site_id"] == site]
        for name, values in group.groupby("series_type", sort=False):
            ax.plot(values["lag_hours"].to_numpy(dtype=np.int64),
                    values["correlation"].to_numpy(dtype=np.float64),
                    label=str(name).capitalize())
        first = group["meter_i"].iloc[0]
        second = group["meter_j"].iloc[0]
        ax.set_title(f"{site}: {first} / {second}", fontsize=9)
        ax.axvline(0, color="grey", linestyle="--")
        ax.axhline(0, color="grey", linewidth=.6)
        ax.set_ylim(-1.05, 1.05)
        ax.grid(alpha=.2)
    axes[0].legend(loc="upper right")
    axes[-1].set_xlabel("Lag (hours): first meter at t, second at t + lag")
    fig.supylabel("Lagged Pearson correlation")
    fig.savefig(output_directory / "cross_correlations.png", dpi=300)
    plt.close(fig)


def plot_stability(stability: pd.DataFrame, output_directory: Path) -> None:

    fig, grid = plt.subplots(1, 2, figsize=(10, 4.5), layout="constrained", squeeze=False)
    axes: list[Axes] = np.asarray(grid, dtype=object).ravel().tolist()
    all_pairs = stability[stability["group"] == "all"]
    maximum = float(all_pairs["rms_difference"].to_numpy(dtype=np.float64).max())
    images: list[AxesImage] = []
    for ax, (name, group) in zip(axes, all_pairs.groupby("series_type", sort=False)):
        matrix = group.pivot(index="block_i", columns="block_j", values="rms_difference")
        images.append(ax.imshow(matrix.to_numpy(dtype=np.float64), cmap="viridis",
                                vmin=0, vmax=max(maximum, 1e-12)))
        ax.set_xticks(np.arange(len(matrix)), [str(block) for block in matrix.columns])
        ax.set_yticks(np.arange(len(matrix)), [str(block) for block in matrix.index])
        ax.set_xlabel("Four-week block")
        ax.set_ylabel("Four-week block")
        ax.set_title(str(name).capitalize())
    fig.colorbar(images[-1], ax=axes, label="RMS difference in correlations", shrink=.8)
    fig.savefig(output_directory / "correlation_stability.png", dpi=300)
    plt.close(fig)
