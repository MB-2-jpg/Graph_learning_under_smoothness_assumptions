from pathlib import Path
import sys
import json
import numpy as np

project_root = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(project_root))

from src.real import experiment_preparation as ep
from src.real import experiment_execution as ee


if __name__ == "__main__":

    parameters_file = (
        project_root / "config" / "real"
        / "experiment_parameters.json"
    )

    with open(parameters_file, "r", encoding="utf-8") as file:

        extension_parameters = json.load(file)

    if any(value is not None for value in extension_parameters.values()):
        raise ValueError("Extensions are not implemented yet")

    seed = 42

    law = np.random.default_rng(seed)

    experiment_directory, output_directory = (
        ep.create_experiment_directory()
    )

    parameters = ep.build_experiment_parameters(
        extension_parameters, seed
    )

    ep.save_experiment_parameters(
        parameters, experiment_directory
    )

    for dataset, directory in ep.get_dataset_directories().items():

        ee.run_dataset_experiment(
            dataset,
            directory,
            experiment_directory,
            law
        )

    print("Experiments completed")