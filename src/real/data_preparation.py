from pathlib import Path
import json
import numpy as np
from numpy.typing import NDArray

from src.real import build_real_graphs as brg
from src.real import control_errors as ce

project_root = Path(__file__).resolve().parents[2]


def create_dataset_directory(dataset: str) -> Path:

    directory = (
        project_root / "data" / "real" / dataset / "data_interim"
    )

    directory.mkdir(parents=True, exist_ok=True)

    i = 1

    while (directory / f"dataset_{i}").exists():
        i += 1

    dataset_directory = directory / f"dataset_{i}"

    dataset_directory.mkdir()

    return dataset_directory


def save_dataset_parameters(
    parameters: dict,
    dataset_directory: Path
) -> None:

    with open(
        dataset_directory / "parameters.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(parameters, file, indent=4)


def save_sample(
    signals_matrix: NDArray[np.float64],
    labels: NDArray[np.int64],
    dataset_directory: Path,
    sample_name: str
) -> None:

    np.savez_compressed(
        dataset_directory / f"{sample_name}.npz",
        X=signals_matrix,
        y=labels
    )


def prepare_usps_data(
    parameters: dict,
    dataset_directory: Path
) -> None:

    signals_matrix, labels = brg.load_usps()

    law = np.random.default_rng(parameters["seed"])

    for repetition in range(1, parameters["numb_repetitions"] + 1):

        sample_signals, sample_labels = brg.build_usps_sample(
            signals_matrix, labels, parameters, law
        )

        save_sample(
            sample_signals,
            sample_labels,
            dataset_directory,
            f"sample_{repetition}"
        )


def prepare_mnist_data(
    parameters: dict,
    dataset_directory: Path
) -> None:

    signals_matrix, labels = brg.load_mnist()

    law = np.random.default_rng(parameters["seed"])

    for configuration in parameters["configurations"]:

        for repetition in range(1, parameters["numb_repetitions"] + 1):

            sample_signals, sample_labels = brg.build_mnist_sample(
                signals_matrix, labels, configuration, parameters, law
            )

            save_sample(
                sample_signals,
                sample_labels,
                dataset_directory,
                f"{configuration}_sample_{repetition}"
            )


def prepare_coil20_data(
    parameters: dict,
    dataset_directory: Path
) -> None:

    signals_matrix, labels = brg.load_coil20()

    law = np.random.default_rng(parameters["seed"])

    for repetition in range(1, parameters["numb_repetitions"] + 1):

        sample_signals, sample_labels = brg.build_coil20_sample(
            signals_matrix, labels, parameters, law
        )

        save_sample(
            sample_signals,
            sample_labels,
            dataset_directory,
            f"sample_{repetition}"
        )


def prepare_data(dataset: str, parameters: dict) -> Path:

    if dataset not in ("USPS", "MNIST", "COIL20"):
        raise ValueError("Unknown dataset")

    ce.error_numb_repetitions(parameters["numb_repetitions"])
    
    dataset_directory = create_dataset_directory(dataset)

    save_dataset_parameters(parameters, dataset_directory)

    if dataset == "USPS":
        prepare_usps_data(parameters, dataset_directory)

    elif dataset == "MNIST":
        prepare_mnist_data(parameters, dataset_directory)

    elif dataset == "COIL20":
        prepare_coil20_data(parameters, dataset_directory)

    return dataset_directory