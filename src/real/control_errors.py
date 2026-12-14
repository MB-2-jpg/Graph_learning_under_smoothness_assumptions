import numpy as np
from numpy.typing import NDArray

VALID_DATASETS = ("USPS", "MNIST", "COIL20")


def error_dataset(dataset: str) -> None:
    if dataset not in VALID_DATASETS:
        raise ValueError(f"dataset must be one of {VALID_DATASETS} !")


def error_numb_nodes(numb_nodes: int) -> None:
    if not np.isfinite(numb_nodes) or numb_nodes < 3:
        raise ValueError("numb_nodes takes values on [3;+inf[")


def error_density(density: float) -> None:
    if not np.isfinite(density) or density <= 0:
        raise ValueError("density (average edges per node) takes values on R+* !")


def error_label_rate(label_rate: float) -> None:
    if not np.isfinite(label_rate) or label_rate <= 0 or label_rate >= 1:
        raise ValueError("label_rate takes values on ]0;1[ !")


def error_numb_neighbours(k: int) -> None:
    if not np.isfinite(k) or k < 1:
        raise ValueError("k (number of neighbours) takes values on [1;+inf[")


def error_model(model: str) -> None:
    if model not in ("log", "dong"):
        raise ValueError("model is 'log' (Algorithm 1) or 'dong' (Algorithm 2) !")


def error_raw_file_missing(path, dataset: str, hint: str) -> None:
    if not path.exists():
        raise FileNotFoundError(
            f"{dataset}: missing raw file {path}.\n"
            f"Expected under data/reel_graphs/{dataset}/data_raw/. {hint}"
        )


def error_class_sizes(
    labels: NDArray[np.int64],
    classes: list[int],
    sizes: list[int]
) -> None:

    if len(classes) != len(sizes):
        raise ValueError("classes and sizes must have the same length")

    for class_label, size in zip(classes, sizes):

        if not isinstance(size, (int, np.integer)):
            raise TypeError("Class size must be an integer")

        if size <= 0:
            raise ValueError("Class size must be strictly positive")

        if size > np.count_nonzero(labels == class_label):
            raise ValueError("Insufficient images in the class")


def error_coil20_sampling(
    available_sizes: NDArray[np.int64],
    mean_sizes: NDArray[np.float64]
) -> None:

    if available_sizes.size != mean_sizes.size:
        raise ValueError("Invalid number of classes")

    if np.any(available_sizes <= 1):
        raise ValueError("Each class must contain at least two images")

    if not np.all(np.isfinite(mean_sizes)):
        raise ValueError("Mean class sizes must be finite")

    if np.any(mean_sizes < 1):
        raise ValueError("Mean class sizes must be at least 1")

    if np.any(mean_sizes > available_sizes):
        raise ValueError("Mean class size exceeds available images")


def error_numb_repetitions(numb_repetitions: int) -> None:

    if not isinstance(numb_repetitions, (int, np.integer)):
        raise TypeError("Number of repetitions must be an integer")

    if numb_repetitions <= 0:
        raise ValueError("Number of repetitions must be strictly positive")


def error_loaded_data(
    signals_matrix: NDArray[np.float64],
    labels: NDArray[np.int64]
) -> None:

    if signals_matrix.ndim != 2:
        raise ValueError("signals_matrix must be two-dimensional")

    if labels.ndim != 1:
        raise ValueError("labels must be one-dimensional")

    if signals_matrix.shape[0] != labels.size:
        raise ValueError("Inconsistent number of images and labels")

    if signals_matrix.size == 0:
        raise ValueError("Empty signals matrix")

    if not np.all(np.isfinite(signals_matrix)):
        raise ValueError("signals_matrix contains non-finite values")
