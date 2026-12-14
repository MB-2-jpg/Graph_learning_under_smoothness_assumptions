from pathlib import Path
import sys
import json

project_root = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(project_root))

from src.real import data_preparation as dp


parameters_file = (
    project_root / "config" / "real" / "data_parameters.json"
)


if __name__ == "__main__":

    with open(parameters_file, "r", encoding="utf-8") as file:
        parameters = json.load(file)

    for dataset, dataset_parameters in parameters.items():

        dataset_directory = dp.prepare_data(
            dataset, dataset_parameters
        )

        print(f"{dataset}: {dataset_directory.name}")