import numpy as np
from numpy.typing import NDArray
from typing import Callable


def error_alpha(alpha: float) -> None:
    if not isinstance(alpha, (int, float, np.integer, np.floating)):
        raise TypeError("alpha must be a real or integer number")

    if not np.isfinite(alpha) or alpha <= -1/5 or alpha == 0:
        raise ValueError("alpha must belong to ]-1/5, 0[ U ]0, +inf[")


def error_sigma(sigma: float) -> None:
    if not isinstance(sigma, (int, float, np.integer, np.floating)):
        raise TypeError("sigma must be a real or integer number")

    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("sigma must be finite and strictly positive")


def error_numb_nodes(numb_nodes: int) -> None:
    if not isinstance(numb_nodes, (int, np.integer)):
        raise TypeError("numb_nodes must be an integer")

    if numb_nodes < 2:
        raise ValueError("numb_nodes must be greater than or equal to 2")


def error_weight_threshold(weight_threshold: float) -> None:
    if not isinstance(weight_threshold, (int, float, np.integer, np.floating)):
        raise TypeError("weight_threshold must be a real or integer number")

    if not np.isfinite(weight_threshold) or not 0 <= weight_threshold <= 1:
        raise ValueError("weight_threshold must belong to [0, 1]")


def error_generator(law: np.random.Generator) -> None:
    if not isinstance(law, np.random.Generator):
        raise TypeError("law must be a numpy random Generator")


def error_c(c: float, numb_nodes: int) -> None:
    if not isinstance(c, (int, float, np.integer, np.floating)):
        raise TypeError("c must be a real or integer number")

    if not np.isfinite(c) or c <= 0 or c > numb_nodes:
        raise ValueError("c must be strictly positive and less than or equal to numb_nodes")


def error_numb_connections(numb_connections: int, numb_nodes: int) -> None:
    if not isinstance(numb_connections, (int, np.integer)):
        raise TypeError("numb_connections must be an integer")

    if numb_connections <= 0 or numb_connections >= numb_nodes:
        raise ValueError("numb_connections must be between 1 and numb_nodes - 1")


def error_numb_signals(numb_signals: int) -> None:
    if not isinstance(numb_signals, (int, np.integer)):
        raise TypeError("numb_signals must be an integer")

    if numb_signals <= 0:
        raise ValueError("numb_signals must be strictly positive")


def error_noise_level(noise_level: float) -> None:
    if not isinstance(noise_level, (int, float, np.integer, np.floating)):
        raise TypeError("noise_level must be a real or integer number")

    if not np.isfinite(noise_level) or noise_level < 0:
        raise ValueError("noise_level must be finite and non-negative")


def error_filter_parameter(a: float) -> None:
    if not isinstance(a, (int, float, np.integer, np.floating)):
        raise TypeError("a must be a real or integer number")

    if not np.isfinite(a) or a < 0:
        raise ValueError("a must be finite and non-negative")


def error_filter_function(filter_function: Callable) -> None:
    if not callable(filter_function):
        raise TypeError("filter_function must be callable")


def error_node_size(node_size: int) -> None:
    if not isinstance(node_size, (int, np.integer)):
        raise TypeError("node_size must be an integer")

    if node_size <= 0:
        raise ValueError("node_size must be strictly positive")


def error_font_size(font_size: int) -> None:
    if not isinstance(font_size, (int, np.integer)):
        raise TypeError("font_size must be an integer")

    if font_size <= 0:
        raise ValueError("font_size must be strictly positive")


def error_file_name(file_name: str) -> None:
    if not isinstance(file_name, str):
        raise TypeError("file_name must be a string")

    if not file_name.strip():
        raise ValueError("file_name must not be empty")

    if "/" in file_name or "\\" in file_name:
        raise ValueError("file_name must not contain path separators")


def error_laplacian_norm(nrm: np.floating) -> None:
    if not np.isfinite(nrm) or nrm <= 0:
        raise ValueError("Laplacian norm must be finite and strictly positive")


def error_adaptive_threshold(weight_boundary: float) -> None:
    if not np.isfinite(weight_boundary) or weight_boundary <= 0:
        raise ValueError("Adaptive threshold must be finite and strictly positive")


def error_eigenvalues(
    eigenvalues: NDArray[np.float64],
    numerical_threshold: float
) -> None:

    error_numerical_threshold(numerical_threshold)

    if np.any(eigenvalues < -numerical_threshold):
        raise ValueError("eigenvalues must be non-negative within numerical precision")


def error_filter_response(
    response: NDArray[np.float64],
    eigenvalues: NDArray[np.float64]
) -> None:

    if response.shape != eigenvalues.shape:
        raise ValueError("Filter response and eigenvalues must have the same shape")

    if not np.all(np.isfinite(response)):
        raise ValueError("Filter response must contain only finite values")


def error_graph_weights_compatibility(
    weights_matrix: NDArray[np.float64],
    graph_weights: NDArray[np.float64]
) -> None:

    if not np.allclose(weights_matrix, graph_weights):
        raise ValueError("Graph and weights matrix are inconsistent")


def error_signals_values(signals: NDArray[np.float64]) -> None:
    if not np.all(np.isfinite(signals)):
        raise ValueError("Signals must contain only finite values")


def error_epsilon(epsilon: float) -> None:
    if not isinstance(epsilon, (int, float, np.integer, np.floating)):
        raise TypeError("epsilon must be a real or integer number")

    if not np.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("epsilon must be finite and strictly positive")


def error_i_max(i_max: int) -> None:
    if not isinstance(i_max, (int, np.integer)):
        raise TypeError("i_max must be an integer")

    if i_max <= 0:
        raise ValueError("i_max must be strictly positive")


def error_weight_init(weight_init: NDArray[np.float64], numb_nodes: int) -> None:
    if weight_init.shape != (numb_nodes * (numb_nodes - 1) // 2,):
        raise ValueError("weight_init has an invalid shape")

    if not np.all(np.isfinite(weight_init)) or np.any(weight_init < 0):
        raise ValueError("weight_init must contain finite and non-negative values")


def error_d_init(d_init: NDArray[np.float64], numb_nodes: int) -> None:
    if d_init.shape != (numb_nodes,):
        raise ValueError("d_init has an invalid shape")

    if not np.all(np.isfinite(d_init)):
        raise ValueError("d_init must contain finite values")


def error_c_init(c_init: float) -> None:
    if not isinstance(c_init, (int, float, np.integer, np.floating)):
        raise TypeError("c_init must be a real or integer number")

    if not np.isfinite(c_init):
        raise ValueError("c_init must be finite")


def error_alpha_kalofolias(alpha: float) -> None:
    if not isinstance(alpha, (int, float, np.integer, np.floating)):
        raise TypeError("alpha must be a real or integer number")

    if not np.isfinite(alpha) or alpha <= 0:
        raise ValueError("alpha must be finite and strictly positive")


def error_beta_kalofolias(beta: float) -> None:
    if not isinstance(beta, (int, float, np.integer, np.floating)):
        raise TypeError("beta must be a real or integer number")

    if not np.isfinite(beta) or beta < 0:
        raise ValueError("beta must be finite and non-negative")


def error_gamma_kalofolias(gamma: float, beta: float, numb_nodes: int) -> None:
    if not isinstance(gamma, (int, float, np.integer, np.floating)):
        raise TypeError("gamma must be a real or integer number")

    gamma_max = 1 / (2 * beta + np.sqrt(2 * (numb_nodes - 1)))

    if not np.isfinite(gamma) or gamma <= 0 or gamma >= gamma_max:
        raise ValueError("gamma must be strictly between 0 and gamma_max")


def error_alpha_dong(alpha: float) -> None:
    if not isinstance(alpha, (int, float, np.integer, np.floating)):
        raise TypeError("alpha must be a real or integer number")

    if not np.isfinite(alpha) or alpha < 0:
        raise ValueError("alpha must be finite and non-negative")


def error_gamma_dong(gamma: float, alpha: float, numb_nodes: int) -> None:
    if not isinstance(gamma, (int, float, np.integer, np.floating)):
        raise TypeError("gamma must be a real or integer number")

    gamma_max = 1 / (4 * alpha * numb_nodes + 2 * np.sqrt(numb_nodes * (numb_nodes - 1) / 2))

    if not np.isfinite(gamma) or gamma <= 0 or gamma >= gamma_max:
        raise ValueError("gamma must be strictly between 0 and gamma_max")


def error_dist_vector(dist_vector: NDArray[np.float64], numb_nodes: int) -> None:
    if dist_vector.shape != (numb_nodes * (numb_nodes - 1) // 2,):
        raise ValueError("dist_vector has an invalid shape")

    if not np.all(np.isfinite(dist_vector)) or np.any(dist_vector < 0):
        raise ValueError("dist_vector must contain finite and non-negative values")


def error_numerical_threshold(numerical_threshold: float) -> None:

    if not isinstance(numerical_threshold, (int, float, np.integer, np.floating)):
        raise TypeError("numerical_threshold must be a real or integer number")

    if not np.isfinite(numerical_threshold) or numerical_threshold < 0:
        raise ValueError("numerical_threshold must be finite and non-negative")


def error_positive_numerical_threshold(numerical_threshold: float) -> None:

    error_numerical_threshold(numerical_threshold)

    if numerical_threshold == 0:
        raise ValueError("numerical_threshold must be strictly positive")


def error_experiment_numerical_thresholds(thresholds: dict) -> None:

    error_positive_numerical_threshold(thresholds["kalofolias"])
    error_positive_numerical_threshold(thresholds["dong"])
    error_positive_numerical_threshold(thresholds["relative_error"])
    error_positive_numerical_threshold(thresholds["rescale_weights_vector"])

    error_numerical_threshold(thresholds["f_measure"])

    if thresholds["f_measure"] >= 1:
        raise ValueError("f_measure numerical threshold must be strictly less than 1")


def error_grid_parameters(grid_parameters: dict) -> None:

    for algorithm in ("baseline", "kalofolias", "dong"):

        parameters = grid_parameters[algorithm]

        min_exponent = parameters["min_exponent"]
        max_exponent = parameters["max_exponent"]
        numb_values = parameters["numb_values"]

        if not np.isfinite(min_exponent) or not np.isfinite(max_exponent):
            raise ValueError("Grid exponents must be finite")

        if min_exponent >= max_exponent:
            raise ValueError("min_exponent must be strictly less than max_exponent")

        if not isinstance(numb_values, (int, np.integer)):
            raise TypeError("numb_values must be an integer")

        if numb_values < 2:
            raise ValueError("numb_values must be at least 2")


def error_baseline_threshold_grid(parameters: dict) -> None:

    min_threshold = parameters["min_threshold"]
    max_threshold = parameters["max_threshold"]
    numb_values = parameters["numb_values"]

    error_weight_threshold(min_threshold)
    error_weight_threshold(max_threshold)

    if min_threshold >= max_threshold:
        raise ValueError("min_threshold must be strictly less than max_threshold")

    if not isinstance(numb_values, (int, np.integer)):
        raise TypeError("numb_values must be an integer")

    if numb_values < 2:
        raise ValueError("numb_values must be at least 2")


def error_optimization_parameters(parameters: dict) -> None:

    for algorithm in ("kalofolias", "dong"):

        optimization = parameters[algorithm]

        error_epsilon(optimization["epsilon"])
        error_i_max(optimization["i_max"])

        gamma_ratio = optimization["gamma_ratio"]

        if not isinstance(gamma_ratio, (int, float, np.integer, np.floating)):
            raise TypeError("gamma_ratio must be a real or integer number")

        if not np.isfinite(gamma_ratio) or not 0 < gamma_ratio < 1:
            raise ValueError("gamma_ratio must be strictly between 0 and 1")

    error_alpha_kalofolias(parameters["kalofolias"]["alpha"])


def error_dataset_name(dataset: str) -> None:

    if not isinstance(dataset, str):
        raise TypeError("dataset must be a string")

    if dataset != "raw":

        if not dataset.startswith("dataset_"):
            raise ValueError("Invalid dataset name, try : data_*number*")

        number = dataset.removeprefix("dataset_")

        if not number.isdigit():
            raise ValueError("Invalid dataset number, try : {1, 2, ...}")
