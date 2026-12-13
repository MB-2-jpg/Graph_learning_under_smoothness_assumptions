import numpy as np
from numpy.typing import NDArray

from src.artificial import experiment_execution as ex
from src.common import evaluation as ev


def build_grids(grid_parameters: dict) -> dict:

    grids = {}

    for algorithm, parameters in grid_parameters.items():

        grids[algorithm] = np.logspace(
            parameters["min_exponent"],
            parameters["max_exponent"],
            parameters["numb_values"]
        ).tolist()

    return grids


def run_grid(
    algorithm: str,
    grid: list[float],
    dist_vectors: list[NDArray[np.float64]],
    weights_vectors_true: list[NDArray[np.float64]],
    numb_nodes: int,
    parameters: dict
) -> list[dict]:

    grid_results = []

    for hyperparameter in grid:

        try:

            results = ex.evaluate_hyperparameter(
                algorithm,
                hyperparameter,
                dist_vectors,
                weights_vectors_true,
                numb_nodes,
                parameters
            )

        except RuntimeError as error:

            if str(error) not in (
                "Kalofolias algorithm did not converge",
                "Dong algorithm did not converge"
            ):
                raise

            grid_results.append({
                "hyperparameter": hyperparameter,
                "converged": False,
                "error": str(error)
            })

            continue

        grid_results.append({
            "hyperparameter": hyperparameter,
            "converged": True,
            **ev.average_metrics(results)
        })

        if algorithm == "baseline":

            threshold_results = ex.evaluate_baseline_f_measure(
                hyperparameter,
                dist_vectors,
                weights_vectors_true,
                parameters
            )

            grouped_results = {}

            for result in threshold_results:

                weight_threshold = result["weight_threshold"]

                grouped_results.setdefault(
                    weight_threshold, []
                ).append(result)

            for weight_threshold, results in grouped_results.items():

                grid_results.append({
                    "hyperparameter": hyperparameter,
                    "weight_threshold": weight_threshold,
                    "converged": True,
                    **ev.average_metrics(results)
                })

    return grid_results


def select_best_hyperparameters(grid_results: list[dict]) -> dict:

    metrics = {
        "f_measure": True,
        "edge_l1": False,
        "edge_l2": False,
        "degree_l1": False,
        "degree_l2": False
    }

    best_results = {}

    for metric, maximize in metrics.items():

        candidates = [
            result for result in grid_results
            if metric in result and result["converged"]
        ]

        if not candidates:

            best_results[metric] = None

            continue

        if maximize:

            best_result = max(
                candidates, key=lambda result: result[metric]
            )

        else:

            best_result = min(
                candidates, key=lambda result: result[metric]
            )

        best_results[metric] = {
            "hyperparameter": best_result["hyperparameter"],
            "value": best_result[metric]
        }

        if "weight_threshold" in best_result:

            best_results[metric]["weight_threshold"] = best_result["weight_threshold"]

    return best_results
