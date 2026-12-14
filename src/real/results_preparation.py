import json
from pathlib import Path

import pandas as pd


ALGORITHMS = ("knn", "kalofolias", "dong")
METRICS = (
    "density", "clustering_error", "miss_rate",
    "unclassifiable_rate", "numb_components", "numb_isolated_nodes"
)


def load_results(experiment_directory: Path) -> pd.DataFrame:

    with (experiment_directory / "parameters.json").open(encoding="utf-8") as file:
        parameters = json.load(file)

    results = []

    for dataset, entry in parameters["samples"].items():
        for sample in entry["files"]:

            file_path = experiment_directory / "results" / dataset / f"{sample}.json"

            with file_path.open(encoding="utf-8") as file:
                sample_results = json.load(file)

            results.extend(sample_results)

    dataframe = pd.DataFrame(results)
    dataframe["configuration"] = dataframe["dataset"]

    mnist_mask = dataframe["dataset"] == "MNIST"
    dataframe.loc[mnist_mask, "configuration"] = (
        dataframe.loc[mnist_mask, "sample"].str.split("_sample_").str[0]
    )

    for metric in METRICS:
        if metric not in dataframe:
            dataframe[metric] = float("nan")

    return dataframe


def select_common_samples(results: pd.DataFrame) -> pd.DataFrame:

    valid_results = results[results["status"] == "success"]

    counts = valid_results.groupby("sample")["algorithm"].nunique()
    common_samples = counts[counts == len(ALGORITHMS)].index

    return valid_results[valid_results["sample"].isin(common_samples)]


def aggregate_results(results: pd.DataFrame, paired: bool) -> pd.DataFrame:

    aggregated_results = []

    for (configuration, target_density), group in results.groupby(
        ["configuration", "target_density"]
    ):

        if paired:
            valid_results = select_common_samples(group)
        else:
            valid_results = group[group["status"] == "success"]

        for algorithm in ALGORITHMS:

            selected_results = valid_results[valid_results["algorithm"] == algorithm]

            result = {
                "configuration": configuration,
                "target_density": target_density,
                "algorithm": algorithm,
                "numb_samples": len(selected_results),
                "total_samples": group["sample"].nunique()
            }

            for metric in METRICS:
                result[metric] = selected_results[metric].mean()
                result[f"{metric}_n"] = selected_results[metric].count()

            aggregated_results.append(result)

    return pd.DataFrame(aggregated_results)
