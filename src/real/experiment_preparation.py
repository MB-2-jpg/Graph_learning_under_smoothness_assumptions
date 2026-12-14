from pathlib import Path
import numpy as np
from numpy.typing import NDArray
import json

from src.real import control_errors as ce
from src.real import grid_search as gs

project_root = Path(__file__).resolve().parents[2]


def load_sample(
    dataset_directory: Path,
    sample_name: str
) -> tuple[NDArray[np.float64], NDArray[np.int64]]:

    with np.load(dataset_directory / f"{sample_name}.npz") as data:

        signals_matrix = data["X"]
        labels = data["y"]

    ce.error_loaded_data(signals_matrix, labels)

    return signals_matrix, labels


def create_experiment_directory() -> tuple[Path, Path]:

    experiments_directory = project_root / "experiments" / "real"
    outputs_directory = project_root / "outputs" / "real"

    i = 1

    while (
        (experiments_directory / f"experiment_{i}").exists()
        or (outputs_directory / f"experiment_{i}").exists()
    ):
        i += 1

    experiment_directory = experiments_directory / f"experiment_{i}"
    output_directory = outputs_directory / f"experiment_{i}"

    (experiment_directory / "results").mkdir(parents=True)
    output_directory.mkdir(parents=True)

    return experiment_directory, output_directory


def save_experiment_parameters(
    parameters: dict,
    experiment_directory: Path
) -> None:

    with open(
        experiment_directory / "parameters.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(parameters, file, indent=4)


def get_dataset_directories() -> dict[str, Path]:

    data_directory = project_root / "data" / "real"

    return {
        "USPS": data_directory / "USPS" / "data_interim" / "dataset_1",
        "MNIST": data_directory / "MNIST" / "data_interim" / "dataset_1",
        "COIL20": data_directory / "COIL20" / "data_interim" / "dataset_1"
    }


def get_sample_names(dataset_directory: Path) -> list[str]:

    return [
        file.stem
        for file in sorted(dataset_directory.glob("*.npz"))
    ]


def generate_label_masks(
    numb_nodes: int,
    label_proportion: float,
    numb_repetitions: int,
    law: np.random.Generator
) -> NDArray[np.bool_]:

    numb_known = round(numb_nodes * label_proportion)

    masks = np.zeros(
        (numb_repetitions, numb_nodes),
        dtype=bool
    )

    for i in range(numb_repetitions):

        indices = law.choice(
            numb_nodes,
            size=numb_known,
            replace=False
        )

        masks[i, indices] = True

    return masks


def get_label_propagation_parameters(
    dataset: str
) -> tuple[float, int]:

    parameters = {
        "USPS": (0.10, 100),
        "MNIST": (0.10, 1),
        "COIL20": (0.50, 100)
    }

    return parameters[dataset]


def save_sample_results(
    results: list[dict],
    experiment_directory: Path,
    dataset: str,
    sample_name: str
) -> None:

    results_directory = (
        experiment_directory / "results" / dataset
    )

    results_directory.mkdir(parents=True, exist_ok=True)

    with open(
        results_directory / f"{sample_name}.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(results, file, indent=4)


def build_experiment_parameters(
    extension_parameters: dict,
    seed: int
) -> dict:

    dataset_directories = get_dataset_directories()

    return {
        "seed": seed,
        "extensions": extension_parameters,
        "datasets": {
            dataset: str(directory.relative_to(project_root))
            for dataset, directory in dataset_directories.items()
        },
        "parameter_grids": {
            algorithm: grid.tolist()
            for algorithm, grid in gs.build_parameter_grids().items()
        },
        "optimization": gs.get_optimization_parameters(),
        "density_parameters": {
            dataset: {
                "target_densities": gs.get_density_parameters(dataset)[0].tolist(),
                "density_tolerance": gs.get_density_parameters(dataset)[1]
            }
            for dataset in dataset_directories
        },
        "label_propagation": {
            dataset: {
                "label_proportion": get_label_propagation_parameters(dataset)[0],
                "numb_repetitions": get_label_propagation_parameters(dataset)[1]
            }
            for dataset in dataset_directories
        }
    }