import numpy as np
from numpy.typing import NDArray

from src.algorithms import algorithms as alg
from src.common import evaluation as ev
from src.common import interim_calcul as ic

def build_parameter_grids() -> dict[str, NDArray]:

    return {
        "knn": np.arange(1, 26),
        "kalofolias": np.logspace(-5, 0, 50),
        "dong": np.logspace(-5, 1, 50)
    }


def get_density_parameters(
    dataset: str
) -> tuple[NDArray[np.float64], float]:

    max_densities = {
        "USPS": 20,
        "MNIST": 18,
        "COIL20": 24
    }

    target_densities = np.arange(
        2, max_densities[dataset] + 1, 2,
        dtype=np.float64
    )

    density_tolerance = 0.5

    return target_densities, density_tolerance


def get_optimization_parameters() -> dict:

    return {
        "kalofolias": {
            "alpha": 1.0,
            "weight_init": 0.0,
            "d_init": 0.0
        },
        "dong": {
            "weight_init": 0.0,
            "c_init": 0.0
        },
        "gamma_ratio": 0.9,
        "epsilon": 1e-4,
        "i_max": 20000,
        "numerical_threshold": 1e-15
    }


def learn_graph(
    algorithm: str,
    dist_vector: NDArray[np.float64],
    numb_nodes: int,
    parameter: float,
    parameters: dict,
    previous_weights: NDArray[np.float64] | None = None
) -> NDArray[np.float64]:

    if algorithm == "knn":
        return alg.algo_knn(
            dist_vector, numb_nodes, int(parameter)
        )

    numb_edges = dist_vector.size

    gamma_ratio = parameters["gamma_ratio"]
    epsilon = parameters["epsilon"]
    i_max = parameters["i_max"]
    numerical_threshold = parameters["numerical_threshold"]

    if algorithm == "kalofolias":

        alpha = parameters["kalofolias"]["alpha"]
        beta = parameter

        weight_init = np.full(
            numb_edges,
            parameters["kalofolias"]["weight_init"],
            dtype=np.float64
        )

        d_init = np.full(
            numb_nodes,
            parameters["kalofolias"]["d_init"],
            dtype=np.float64
        )

        if previous_weights is not None:

            indices_i, indices_j = np.triu_indices(
                numb_nodes, k=1
            )

            degrees = ic.multiply_S(
                previous_weights,
                indices_i,
                indices_j,
                numb_nodes
            )

            if np.all(degrees > numerical_threshold):

                weight_init = previous_weights.copy()
                d_init = -alpha / degrees

        gamma = gamma_ratio / (
            2 * beta + np.sqrt(2 * (numb_nodes - 1))
        )

        return alg.algo_Kalofolias(
            dist_vector, alpha, beta, weight_init,
            d_init, gamma, epsilon, i_max,
            numerical_threshold
        )

    if algorithm == "dong":

        alpha = parameter

        weight_init = np.full(
            numb_edges,
            parameters["dong"]["weight_init"],
            dtype=np.float64
        )

        c_init = parameters["dong"]["c_init"]

        gamma = gamma_ratio / (
            4 * alpha * numb_nodes
            + 2 * np.sqrt(numb_edges)
        )

        return alg.algo_Dong_Al(
            dist_vector, alpha, weight_init,
            c_init, gamma, epsilon, i_max,
            numerical_threshold
        )

    raise ValueError("Unknown algorithm")


def run_grid(
    algorithm: str,
    dist_vector: NDArray[np.float64],
    numb_nodes: int,
    parameter_grid: NDArray,
    parameters: dict
) -> list[dict]:

    results = []
    previous_weights = None

    for parameter in parameter_grid:

        print(
            f"{algorithm} - parameter = {parameter}",
            flush=True
        )

        try:
            weights_vector = learn_graph(
                algorithm,
                dist_vector,
                numb_nodes,
                float(parameter),
                parameters,
                previous_weights
            )

        except RuntimeError as error:
            print(f"{algorithm} - {parameter}: {error}")
            continue

        density = ev.graph_density(
            weights_vector,
            numb_nodes,
            parameters["numerical_threshold"]
        )

        if algorithm == "kalofolias":

            components, isolated_nodes = ev.graph_connectivity(
                weights_vector,
                numb_nodes,
                parameters["numerical_threshold"]
            )

            print(
                f"Beta = {parameter:.6e} | "
                f"Density = {density:.4f} | "
                f"Components = {components} | "
                f"Isolated nodes = {isolated_nodes}",
                flush=True
            )

            if isolated_nodes > 0:
                print("Invalid Kalofolias graph", flush=True)
                continue

            previous_weights = weights_vector.copy()

        results.append({
            "parameter": float(parameter),
            "density": density,
            "weights_vector": weights_vector
        })

    return results


def select_graph_for_density(
    results: list[dict],
    target_density: float,
    density_tolerance: float
) -> dict | None:

    if not results:
        return None

    best_result = min(
        results,
        key=lambda result: abs(
            result["density"] - target_density
        )
    )

    if abs(best_result["density"] - target_density) > density_tolerance:
        return None

    return best_result


def evaluate_selected_graph(
    result: dict,
    target_density: float,
    labels: NDArray[np.int64],
    masks: NDArray[np.bool_],
    numerical_threshold: float,
    law: np.random.Generator,
    compute_clustering: bool
) -> dict:

    metrics = ev.real_data_metrics(
        result["weights_vector"],
        labels,
        masks,
        numerical_threshold,
        law,
        compute_clustering
    )

    return {
        "parameter": result["parameter"],
        "target_density": float(target_density),
        **metrics
    }


def run_algorithm_experiment(
    algorithm: str,
    dist_vector: NDArray[np.float64],
    labels: NDArray[np.int64],
    masks: NDArray[np.bool_],
    parameter_grid: NDArray,
    target_densities: NDArray[np.float64],
    density_tolerance: float,
    parameters: dict,
    law: np.random.Generator,
    compute_clustering: bool
) -> list[dict]:

    grid_results = run_grid(
        algorithm,
        dist_vector,
        labels.size,
        parameter_grid,
        parameters
    )

    results = []

    for target_density in target_densities:

        selected_graph = select_graph_for_density(
            grid_results,
            target_density,
            density_tolerance
        )

        if selected_graph is None:

            results.append({
                "target_density": float(target_density),
                "status": "density_not_reached"
            })

            continue

        metrics = evaluate_selected_graph(
            selected_graph,
            target_density,
            labels,
            masks,
            parameters["numerical_threshold"],
            law,
            compute_clustering
        )

        results.append({
            **metrics,
            "status": "success"
        })

    return results
