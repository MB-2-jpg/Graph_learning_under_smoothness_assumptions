import numpy as np
from numpy.typing import NDArray
from pathlib import Path
from scipy.io import arff
import io
import pandas as pd
from PIL import Image

from src.real import control_errors as ce

project_root = Path(__file__).resolve().parents[2]


def subsample_classes(
    signals_matrix: NDArray[np.float64],
    labels: NDArray[np.int64],
    classes: list[int],
    sizes: list[int],
    law: np.random.Generator
) -> tuple[NDArray[np.float64], NDArray[np.int64]]:

    ce.error_loaded_data(signals_matrix, labels)
    ce.error_class_sizes(labels, classes, sizes)

    lst_indices = []

    for class_label, size in zip(classes, sizes, strict=True):

        indices = np.flatnonzero(labels == class_label)

        selected_indices = law.choice(
            indices, size=size, replace=False
        )

        lst_indices.append(selected_indices)

    selected_indices = np.concatenate(lst_indices)

    return signals_matrix[selected_indices], labels[selected_indices]


def build_usps_sample(
    signals_matrix: NDArray[np.float64],
    labels: NDArray[np.int64],
    parameters: dict,
    law: np.random.Generator
) -> tuple[NDArray[np.float64], NDArray[np.int64]]:

    return subsample_classes(
        signals_matrix=signals_matrix,
        labels=labels,
        classes=parameters["classes"],
        sizes=parameters["class_sizes"],
        law=law
    )


def build_mnist_sample(
    signals_matrix: NDArray[np.float64],
    labels: NDArray[np.int64],
    configuration: str,
    parameters: dict,
    law: np.random.Generator
) -> tuple[NDArray[np.float64], NDArray[np.int64]]:

    return subsample_classes(
        signals_matrix=signals_matrix,
        labels=labels,
        classes=parameters["classes"],
        sizes=parameters["configurations"][configuration],
        law=law
    )


def build_coil20_sample(
    signals_matrix: NDArray[np.float64],
    labels: NDArray[np.int64],
    parameters: dict,
    law: np.random.Generator
) -> tuple[NDArray[np.float64], NDArray[np.int64]]:

    classes, available_sizes = np.unique(
        labels, return_counts=True
    )

    min_mean = parameters["min_mean_class_size"]
    max_mean = parameters["max_mean_class_size"]
    exponent = parameters["growth_exponent"]

    mean_sizes = min_mean + (max_mean - min_mean) * (
        np.linspace(0, 1, parameters["numb_classes"]) ** exponent
    )

    ce.error_coil20_sampling(available_sizes, mean_sizes)

    probabilities = (mean_sizes - 1) / (available_sizes - 1)

    sizes = 1 + law.binomial(
        available_sizes - 1, probabilities
    )

    return subsample_classes(
        signals_matrix=signals_matrix,
        labels=labels,
        classes=classes.tolist(),
        sizes=sizes.tolist(),
        law=law
    )


def build_sample(
    dataset: str,
    signals_matrix: NDArray[np.float64],
    labels: NDArray[np.int64],
    parameters: dict,
    law: np.random.Generator,
    configuration: str = "balanced"
) -> tuple[NDArray[np.float64], NDArray[np.int64]]:

    if dataset == "USPS":
        return build_usps_sample(
            signals_matrix, labels, parameters, law
        )

    if dataset == "MNIST":
        return build_mnist_sample(
            signals_matrix, labels, configuration, parameters, law
        )

    if dataset == "COIL20":
        return build_coil20_sample(
            signals_matrix, labels, parameters, law
        )

    raise ValueError("Unknown dataset")


def load_usps() -> tuple[NDArray[np.float64], NDArray[np.int64]]:

    raw_file = (
        project_root / "data" / "real" / "USPS"
        / "data_raw" / "usps.arff"
    )

    table, _ = arff.loadarff(str(raw_file))

    data = np.array(table.tolist(), dtype=np.float64)

    signals_matrix = data[:, 1:]
    labels = data[:, 0].astype(np.int64) % 10

    return signals_matrix, labels


def load_mnist() -> tuple[NDArray[np.float64], NDArray[np.int64]]:

    raw_directory = (
        project_root / "data" / "real" / "MNIST" / "data_raw"
    )

    files = sorted(raw_directory.glob("*.parquet"))

    data = pd.concat(
        [pd.read_parquet(file) for file in files],
        ignore_index=True
    )

    signals_matrix = np.stack([
        np.asarray(
            Image.open(io.BytesIO(cell["bytes"])),
            dtype=np.float64
        ).ravel()
        for cell in data["image"]
    ])

    labels = data["label"].to_numpy(dtype=np.int64)

    return signals_matrix, labels


def load_coil20() -> tuple[NDArray[np.float64], NDArray[np.int64]]:

    raw_file = (
        project_root / "data" / "real" / "COIL20"
        / "data_raw" / "coil20.npz"
    )

    with np.load(raw_file) as data:

        signals_matrix = np.asarray(
            data["X"], dtype=np.float64
        )

        labels = np.asarray(
            data["y"], dtype=np.int64
        ).ravel()

    return signals_matrix, labels


def load_dataset(
    dataset: str
) -> tuple[NDArray[np.float64], NDArray[np.int64]]:

    if dataset == "USPS":
        return load_usps()

    if dataset == "MNIST":
        return load_mnist()

    if dataset == "COIL20":
        return load_coil20()

    raise ValueError("Unknown dataset")

