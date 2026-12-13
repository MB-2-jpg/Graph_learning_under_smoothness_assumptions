import numpy as np
from numpy.typing import NDArray

from src.common import interim_calcul as ic


def f_measure(
    weights_vector_true: NDArray[np.float64],
    weights_vector_estimated: NDArray[np.float64],
    numerical_threshold: float
) -> float:

    true_edges = weights_vector_true > numerical_threshold * np.max(weights_vector_true)
    estimated_edges = weights_vector_estimated > numerical_threshold * np.max(weights_vector_estimated)

    true_positives = np.count_nonzero(true_edges & estimated_edges)

    if true_positives == 0:
        return 0.0

    precision = true_positives / np.count_nonzero(estimated_edges)
    recall = true_positives / np.count_nonzero(true_edges)

    return 2 * precision * recall / (precision + recall)


def relative_error(
    vector_true: NDArray[np.float64],
    vector_estimated: NDArray[np.float64],
    norm_order: int,
    numerical_threshold: float
) -> float:

    return float(
        np.linalg.norm(vector_estimated - vector_true, ord=norm_order)
        / max(np.linalg.norm(vector_true, ord=norm_order), numerical_threshold)
    )


def rescale_weights_vector(
    weights_vector_true: NDArray[np.float64],
    weights_vector_estimated: NDArray[np.float64],
    norm_order: int,
    numerical_threshold: float
) -> NDArray[np.float64]:

    estimated_norm = np.linalg.norm(weights_vector_estimated, ord=norm_order)
    true_norm = np.linalg.norm(weights_vector_true, ord=norm_order)

    if estimated_norm <= numerical_threshold:
        return np.zeros_like(weights_vector_estimated)

    return weights_vector_estimated * (true_norm / estimated_norm)


def edge_errors(
    weights_vector_true: NDArray[np.float64],
    weights_vector_estimated: NDArray[np.float64],
    rescale_numerical_threshold: float,
    relative_error_numerical_threshold: float
) -> dict[str, float]:

    weights_vector_l1 = rescale_weights_vector(
        weights_vector_true, weights_vector_estimated, 1,
        rescale_numerical_threshold
    )

    weights_vector_l2 = rescale_weights_vector(
        weights_vector_true, weights_vector_estimated, 2,
        rescale_numerical_threshold
    )

    return {
        "edge_l1": relative_error(
            weights_vector_true, weights_vector_l1, 1,
            relative_error_numerical_threshold
        ),
        "edge_l2": relative_error(
            weights_vector_true, weights_vector_l2, 2,
            relative_error_numerical_threshold
        )
    }


def degree_errors(
    weights_vector_true: NDArray[np.float64],
    weights_vector_estimated: NDArray[np.float64],
    numb_nodes: int,
    rescale_numerical_threshold: float,
    relative_error_numerical_threshold: float
) -> dict[str, float]:

    indices_i, indices_j = np.triu_indices(numb_nodes, k=1)

    weights_vector_l1 = rescale_weights_vector(
        weights_vector_true, weights_vector_estimated, 1,
        rescale_numerical_threshold
    )

    weights_vector_l2 = rescale_weights_vector(
        weights_vector_true, weights_vector_estimated, 2,
        rescale_numerical_threshold
    )

    degrees_true = ic.multiply_S(
        weights_vector_true, indices_i, indices_j, numb_nodes
    )

    degrees_l1 = ic.multiply_S(
        weights_vector_l1, indices_i, indices_j, numb_nodes
    )

    degrees_l2 = ic.multiply_S(
        weights_vector_l2, indices_i, indices_j, numb_nodes
    )

    return {
        "degree_l1": relative_error(
            degrees_true, degrees_l1, 1,
            relative_error_numerical_threshold
        ),
        "degree_l2": relative_error(
            degrees_true, degrees_l2, 2,
            relative_error_numerical_threshold
        )
    }


def artificial_metrics(
    weights_vector_true: NDArray[np.float64],
    weights_vector_estimated: NDArray[np.float64],
    numb_nodes: int,
    f_measure_numerical_threshold: float,
    rescale_numerical_threshold: float,
    relative_error_numerical_threshold: float
) -> dict[str, float]:

    return {
        "f_measure": f_measure(
            weights_vector_true, weights_vector_estimated,
            f_measure_numerical_threshold
        ),
        **edge_errors(
            weights_vector_true, weights_vector_estimated,
            rescale_numerical_threshold,
            relative_error_numerical_threshold
        ),
        **degree_errors(
            weights_vector_true, weights_vector_estimated, numb_nodes,
            rescale_numerical_threshold,
            relative_error_numerical_threshold
        )
    }


def best_threshold_f_measure(
    weights_vector_true: NDArray[np.float64],
    weights_vector_estimated: NDArray[np.float64],
    numerical_threshold: float
) -> tuple[float, float]:

    true_edges = weights_vector_true > numerical_threshold * np.max(weights_vector_true)

    indices = np.flatnonzero(
        weights_vector_estimated > numerical_threshold * np.max(weights_vector_estimated)
    )

    if indices.size == 0 or np.count_nonzero(true_edges) == 0:
        return 0.0, 0.0

    sorted_indices = indices[
        np.argsort(-weights_vector_estimated[indices])
    ]

    sorted_weights = weights_vector_estimated[sorted_indices]

    true_positives = np.cumsum(true_edges[sorted_indices])

    numb_edges = np.arange(1, sorted_indices.size + 1)

    scores = 2 * true_positives / (
        numb_edges + np.count_nonzero(true_edges)
    )

    valid_indices = np.flatnonzero(
        np.r_[sorted_weights[:-1] != sorted_weights[1:], True]
    )

    best_index = valid_indices[np.argmax(scores[valid_indices])]

    return float(scores[best_index]), float(sorted_weights[best_index])


def average_metrics(results: list[dict]) -> dict[str, float]:

    metric_names = [
        "f_measure",
        "edge_l1",
        "edge_l2",
        "degree_l1",
        "degree_l2"
    ]

    return {
        metric: float(np.mean([result[metric] for result in results]))
        for metric in metric_names
        if metric in results[0]
    }
