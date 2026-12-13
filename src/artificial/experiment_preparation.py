from pathlib import Path
import json
import numpy as np
import pandas as pd
from numpy.typing import NDArray

from src.common import interim_calcul as ic
from src.artificial import grid_search as gs
from src.artificial import control_errors as ce

project_root = Path(__file__).resolve().parents[2]

experiments_directory = project_root / "experiments" / "artificial"
experiments_directory.mkdir(parents=True, exist_ok=True)


def create_experiment_directory() -> Path:

    experiment_numbers = []

    for directory in experiments_directory.iterdir():

        if directory.is_dir() and directory.name.startswith("experiment_"):

            number = directory.name.removeprefix("experiment_")

            if number.isdigit():
                experiment_numbers.append(int(number))

    experiment_number = max(experiment_numbers, default=0) + 1

    experiment_directory = experiments_directory / f"experiment_{experiment_number}"

    experiment_directory.mkdir(exist_ok=False)

    (experiment_directory / "results").mkdir()

    return experiment_directory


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


def prepare_experiment(parameters: dict) -> tuple[Path, Path, dict]:
    ce.error_experiment_numerical_thresholds(parameters["numerical_thresholds"])
    ce.error_grid_parameters(parameters["grid_search"])
    ce.error_baseline_threshold_grid(parameters["baseline_threshold_grid"])
    ce.error_optimization_parameters(parameters["optimization"])
    ce.error_dataset_name(parameters["dataset"])
    
    dataset_directory = (
        project_root / "data" / "artificial" / parameters["dataset"]
    )

    with open(
        dataset_directory / "parameters.json",
        "r",
        encoding="utf-8"
    ) as file:

        dataset_parameters = json.load(file)

    grids = gs.build_grids(parameters["grid_search"])

    experiment_parameters = {
        **parameters,
        "dataset_parameters": dataset_parameters,
        "grids": grids
    }

    experiment_directory = create_experiment_directory()

    save_experiment_parameters(
        experiment_parameters,
        experiment_directory
    )

    return experiment_directory, dataset_directory, experiment_parameters


def load_configuration_data(
    dataset_directory: Path,
    graph_type: int,
    filter_name: str,
    numb_repetitions: int
) -> tuple[list[NDArray[np.float64]], list[NDArray[np.float64]]]:

    dist_vectors = []
    weights_vectors_true = []

    for repetition in range(1, numb_repetitions + 1):

        file_name = f"type_{graph_type}_rep_{repetition}"

        weights_matrix = pd.read_csv(
            dataset_directory / "weights" / f"{file_name}.csv",
            index_col=0
        ).to_numpy(dtype=np.float64)

        signals_matrix = pd.read_csv(
            dataset_directory / "signals" / f"{file_name}_{filter_name}.csv",
            index_col=0
        ).to_numpy(dtype=np.float64)

        dist_vectors.append(ic.compute_dist_vector(signals_matrix))

        weights_vectors_true.append(ic.build_weights_vector(weights_matrix))

    return dist_vectors, weights_vectors_true


def save_configuration_results(
    experiment_directory: Path,
    graph_type: int,
    filter_name: str,
    results: dict
) -> None:

    file_name = f"type_{graph_type}_{filter_name}.json"

    with open(
        experiment_directory / "results" / file_name,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(results, file, indent=4)


def save_summary_table(experiment_directory: Path) -> None:

    rows = []

    for file in sorted((experiment_directory / "results").glob("*.json")):

        with open(file, "r", encoding="utf-8") as source:

            results = json.load(source)

        _, graph_type, filter_name = file.stem.split("_", 2)

        for algorithm, algorithm_results in results.items():

            row = {
                "graph_type": int(graph_type),
                "filter": filter_name,
                "algorithm": algorithm
            }

            for metric, result in algorithm_results["best_results"].items():

                row[metric] = result["value"] if result is not None else np.nan

            rows.append(row)

    dataframe = pd.DataFrame(rows)

    dataframe.to_csv(
        experiment_directory / "results" / "summary.csv",
        index=False
    )
