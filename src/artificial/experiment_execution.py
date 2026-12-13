import numpy as np
from numpy.typing import NDArray

from src.algorithms import algorithms as alg
from src.common import evaluation as ev

def run_algorithm(
    algorithm: str,
    dist_vector: NDArray[np.float64],
    hyperparameter: float,
    numb_nodes: int,
    parameters: dict
) -> NDArray[np.float64]:

    if algorithm == "baseline":

        return alg.algo_baseline(
            dist_vector,
            sigma=hyperparameter
        )

    optimization = parameters["optimization"][algorithm]
    numerical_threshold = parameters["numerical_thresholds"][algorithm]

    m = numb_nodes
    numb_edges = m * (m - 1) // 2

    weight_init = np.full(
        numb_edges,
        optimization["weight_init"],
        dtype=np.float64
    )

    if algorithm == "kalofolias":

        beta = hyperparameter

        d_init = np.full(
            m,
            optimization["d_init"],
            dtype=np.float64
        )

        gamma = optimization["gamma_ratio"] / (
            2 * beta + np.sqrt(2 * (m - 1))
        )

        return alg.algo_Kalofolias(
            dist_vector=dist_vector,
            alpha=optimization["alpha"],
            beta=beta,
            weight_init=weight_init,
            d_init=d_init,
            gamma=gamma,
            epsilon=optimization["epsilon"],
            i_max=optimization["i_max"],
            numerical_threshold=numerical_threshold
        )

    if algorithm == "dong":

        alpha = hyperparameter

        gamma = optimization["gamma_ratio"] / (
            4 * alpha * m + 2 * np.sqrt(numb_edges)
        )

        return alg.algo_Dong_Al(
            dist_vector=dist_vector,
            alpha=alpha,
            weight_init=weight_init,
            c_init=optimization["c_init"],
            gamma=gamma,
            epsilon=optimization["epsilon"],
            i_max=optimization["i_max"],
            numerical_threshold=numerical_threshold
        )

    raise ValueError("Unknown algorithm")


def evaluate_algorithm(
    algorithm: str,
    weights_vector_true: NDArray[np.float64],
    weights_vector_estimated: NDArray[np.float64],
    numb_nodes: int,
    parameters: dict
) -> dict[str, float]:

    thresholds = parameters["numerical_thresholds"]

    if algorithm == "baseline":

        return {
            **ev.edge_errors(
                weights_vector_true,
                weights_vector_estimated,
                thresholds["rescale_weights_vector"],
                thresholds["relative_error"]
            ),
            **ev.degree_errors(
                weights_vector_true,
                weights_vector_estimated,
                numb_nodes,
                thresholds["rescale_weights_vector"],
                thresholds["relative_error"]
            )
        }

    return ev.artificial_metrics(
        weights_vector_true,
        weights_vector_estimated,
        numb_nodes,
        thresholds["f_measure"],
        thresholds["rescale_weights_vector"],
        thresholds["relative_error"]
    )


def evaluate_hyperparameter(
    algorithm: str,
    hyperparameter: float,
    dist_vectors: list[NDArray[np.float64]],
    weights_vectors_true: list[NDArray[np.float64]],
    numb_nodes: int,
    parameters: dict
) -> list[dict]:

    results = []

    for repetition, (dist_vector, weights_vector_true) in enumerate(
        zip(dist_vectors, weights_vectors_true, strict=True), start=1
    ):

        weights_vector_estimated = run_algorithm(
            algorithm,
            dist_vector,
            hyperparameter,
            numb_nodes,
            parameters
        )

        metrics = evaluate_algorithm(
            algorithm,
            weights_vector_true,
            weights_vector_estimated,
            numb_nodes,
            parameters
        )

        results.append({
            "repetition": repetition,
            **metrics
        })

    return results


def evaluate_baseline_f_measure(
    sigma: float,
    dist_vectors: list[NDArray[np.float64]],
    weights_vectors_true: list[NDArray[np.float64]],
    parameters: dict
) -> list[dict]:

    threshold_parameters = parameters["baseline_threshold_grid"]

    thresholds = np.linspace(
        threshold_parameters["min_threshold"],
        threshold_parameters["max_threshold"],
        threshold_parameters["numb_values"]
    )

    numerical_threshold = parameters["numerical_thresholds"]["f_measure"]

    results = []

    for repetition, (dist_vector, weights_vector_true) in enumerate(
        zip(dist_vectors, weights_vectors_true, strict=True), start=1
    ):

        weights_vector_estimated = alg.algo_baseline(
            dist_vector, sigma
        )

        for weight_threshold in thresholds:

            thresholded_weights = np.where(
                weights_vector_estimated >= weight_threshold,
                weights_vector_estimated,
                0.0
            )

            score = ev.f_measure(
                weights_vector_true,
                thresholded_weights,
                numerical_threshold
            )

            results.append({
                "repetition": repetition,
                "sigma": sigma,
                "weight_threshold": float(weight_threshold),
                "f_measure": score
            })

    return results
