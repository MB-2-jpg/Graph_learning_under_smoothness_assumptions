from pathlib import Path
import numpy as np

from src.common import interim_calcul as ic
from src.real import experiment_preparation as ep
from src.real import grid_search as gs


def run_sample_experiment(
    dataset: str,
    dataset_directory: Path,
    sample_name: str,
    law: np.random.Generator
) -> list[dict]:

    signals_matrix, labels = ep.load_sample(
        dataset_directory, sample_name
    )

    dist_vector = ic.normalize_dist_vector(
        ic.compute_dist_vector(signals_matrix)
    )

    label_proportion, numb_repetitions = (
        ep.get_label_propagation_parameters(dataset)
    )

    masks = ep.generate_label_masks(
        labels.size,
        label_proportion,
        numb_repetitions,
        law
    )

    parameter_grids = gs.build_parameter_grids()
    parameters = gs.get_optimization_parameters()

    target_densities, density_tolerance = (
        gs.get_density_parameters(dataset)
    )

    compute_clustering = dataset != "MNIST"

    results = []

    for algorithm, parameter_grid in parameter_grids.items():

        algorithm_results = gs.run_algorithm_experiment(
            algorithm,
            dist_vector,
            labels,
            masks,
            parameter_grid,
            target_densities,
            density_tolerance,
            parameters,
            law,
            compute_clustering
        )

        for result in algorithm_results:

            results.append({
                "dataset": dataset,
                "sample": sample_name,
                "algorithm": algorithm,
                **result
            })

    return results


def run_dataset_experiment(
    dataset: str,
    dataset_directory: Path,
    experiment_directory: Path,
    law: np.random.Generator
) -> None:

    sample_names = ep.get_sample_names(
        dataset_directory
    )

    for i, sample_name in enumerate(sample_names, start=1):

        print(
            f"{dataset} - {sample_name} "
            f"({i}/{len(sample_names)})"
        )

        results = run_sample_experiment(
            dataset,
            dataset_directory,
            sample_name,
            law
        )

        ep.save_sample_results(
            results,
            experiment_directory,
            dataset,
            sample_name
        )