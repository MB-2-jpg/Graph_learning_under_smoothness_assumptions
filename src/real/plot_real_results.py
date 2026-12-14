import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from src.real import results_preparation as rp


COLORS = {"knn": "#E69F00", "kalofolias": "#D55E00", "dong": "#0072B2"}
LABELS = {"knn": "k-NN", "kalofolias": "Kalofolias", "dong": "Dong et al."}


def plot_metric(
    ax: Axes,
    results: pd.DataFrame,
    metric: str,
    paired: bool,
    line_style: str = "-",
    label_suffix: str = ""
) -> None:

    density_column = "target_density" if paired else "density"

    for algorithm in rp.ALGORITHMS:

        algorithm_results = results[results["algorithm"] == algorithm]
        algorithm_results = algorithm_results.sort_values("target_density")

        ax.plot(
            algorithm_results[density_column],
            algorithm_results[metric],
            color=COLORS[algorithm],
            linestyle=line_style,
            marker="o" if line_style == "-" else None,
            markersize=3,
            label=LABELS[algorithm] + label_suffix
        )


def format_axis(ax: Axes, title: str, ylabel: str, paired: bool) -> None:

    ax.set_title(title)
    ax.set_xlabel("Target density (± 0.5)" if paired else "Mean graph density")
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.2)
    ax.legend(fontsize=7)


def save_figure(fig: Figure, output_directory: Path, file_name: str) -> None:

    output_directory.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_directory / file_name, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_dataset_results(
    results: pd.DataFrame,
    dataset: str,
    numb_classes: int,
    paired: bool,
    output_directory: Path
) -> None:

    dataset_results = results[results["configuration"] == dataset]
    suffix = "paired_all" if paired else "available"

    fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")

    plot_metric(axes[0], dataset_results, "clustering_error", paired)
    plot_metric(axes[1], dataset_results, "miss_rate", paired)
    plot_metric(axes[2], dataset_results, "numb_components", paired)

    if dataset == "COIL20":
        plot_metric(axes[1], dataset_results, "unclassifiable_rate", paired, "--", " (unclassifiable)")

    plot_metric(axes[2], dataset_results, "numb_isolated_nodes", paired, "--", " (isolated)")
    axes[2].axhline(numb_classes, color="black", linestyle=":", label="Number of classes")

    format_axis(axes[0], "Spectral clustering", "Clustering error", paired)
    format_axis(axes[1], "Label propagation", "Classification error / proportion" if dataset == "COIL20" else "Conditional classification error", paired)
    format_axis(axes[2], "Connectivity", "Number of components / nodes", paired)

    fig.suptitle(f"{dataset} - {'common samples' if paired else 'available samples'}")
    save_figure(fig, output_directory, f"{dataset}_{suffix}.png")


def plot_mnist_results(
    results: pd.DataFrame,
    paired: bool,
    output_directory: Path
) -> None:

    configurations = {
        "unbalanced_2": "40 ones / 160 twos",
        "balanced": "100 ones / 100 twos",
        "unbalanced_1": "160 ones / 40 twos"
    }

    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True, layout="constrained")

    for ax, (configuration, title) in zip(axes, configurations.items()):

        configuration_results = results[results["configuration"] == configuration]

        plot_metric(ax, configuration_results, "miss_rate", paired)
        plot_metric(ax, configuration_results, "unclassifiable_rate", paired, "--", " (unclassifiable)")
        format_axis(ax, title, "Classification error / proportion", paired)

    suffix = "paired_all" if paired else "available"
    fig.suptitle(f"MNIST - {'common samples' if paired else 'available samples'}")
    save_figure(fig, output_directory, f"MNIST_{suffix}.png")


def plot_density_coverage(
    available_results: pd.DataFrame,
    paired_results: pd.DataFrame,
    output_directory: Path
) -> None:

    configurations = ("USPS", "unbalanced_2", "balanced", "unbalanced_1", "COIL20")
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), layout="constrained")

    for ax, configuration in zip(axes.flat, configurations):

        data = available_results[available_results["configuration"] == configuration].copy()
        data["coverage"] = 100 * data["numb_samples"] / data["total_samples"]

        plot_metric(ax, data, "coverage", True)

        common = paired_results[
            (paired_results["configuration"] == configuration)
            & (paired_results["algorithm"] == "knn")
        ].sort_values("target_density")

        ax.plot(
            common["target_density"],
            100 * common["numb_samples"] / common["total_samples"],
            color="black", linestyle="--", label="Common samples"
        )

        format_axis(ax, configuration, "Coverage (%)", True)
        ax.set_ylim(-3, 103)

    axes.flat[-1].axis("off")
    save_figure(fig, output_directory, "coverage.png")


def plot_coil_class_sizes(
    project_root: Path,
    experiment_directory: Path,
    output_directory: Path
) -> None:

    with (experiment_directory / "parameters.json").open(encoding="utf-8") as file:
        parameters = json.load(file)

    entry = parameters["samples"]["COIL20"]
    data_directory = project_root / Path(entry["directory"].replace("\\", "/"))
    sample_path = data_directory / "sample_1.npz"

    if hashlib.sha256(sample_path.read_bytes()).hexdigest() != entry["files"]["sample_1"]:
        raise ValueError(f"Sample does not match the experiment: {sample_path}")

    with np.load(sample_path, allow_pickle=False) as data:
        labels = data["y"]

    classes, class_sizes = np.unique(labels, return_counts=True)

    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    ax.bar(classes, class_sizes, color=COLORS["dong"])
    ax.set_xlabel("Class")
    ax.set_ylabel("Number of images")
    ax.set_title("COIL-20 - Class sizes (sample 1)")
    ax.set_xticks(classes)
    save_figure(fig, output_directory, "COIL20_class_sizes.png")
