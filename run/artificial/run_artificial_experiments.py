from pathlib import Path
import sys
import json

project_root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(project_root))

from src.artificial import experiment_preparation as ep
from src.artificial import grid_search as gs

parameters_file = project_root / "config" / "artificial" / "experiment_parameters.json"


if __name__ == "__main__":

    with open(parameters_file, "r", encoding="utf-8") as file:

        parameters = json.load(file)

    experiment_directory, dataset_directory, parameters = ep.prepare_experiment(
        parameters
    )

    dataset_parameters = parameters["dataset_parameters"]

    numb_nodes = dataset_parameters["graphs"]["numb_nodes"]
    numb_repetitions = dataset_parameters["numb_repetitions"]

    for graph_type in range(1, 5):

        for filter_name in dataset_parameters["filters"]:

            dist_vectors, weights_vectors_true = ep.load_configuration_data(
                dataset_directory,
                graph_type,
                filter_name,
                numb_repetitions
            )

            results = {}

            for algorithm, grid in parameters["grids"].items():

                grid_results = gs.run_grid(
                    algorithm,
                    grid,
                    dist_vectors,
                    weights_vectors_true,
                    numb_nodes,
                    parameters
                )

                results[algorithm] = {
                    "grid_results": grid_results,
                    "best_results": gs.select_best_hyperparameters(grid_results)
                }

            ep.save_configuration_results(
                experiment_directory,
                graph_type,
                filter_name,
                results
            )

    ep.save_summary_table(experiment_directory)

    print(f"Experiment completed: {experiment_directory.name}")
