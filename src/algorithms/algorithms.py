import numpy as np
from numpy.typing import NDArray

from src.common import interim_calcul as ic
from src.artificial import control_errors as ce


def algo_baseline(
    dist_vector: NDArray[np.float64],
    sigma: float
) -> NDArray[np.float64]:

    ce.error_sigma(sigma)

    return np.exp(-dist_vector / (2 * sigma**2))


def algo_Kalofolias(
    dist_vector: NDArray[np.float64],
    alpha: float,
    beta: float,
    weight_init: NDArray[np.float64],
    d_init: NDArray[np.float64],
    gamma: float,
    epsilon: float,
    i_max: int,
    numerical_threshold: float
) -> NDArray[np.float64]:

    m = d_init.size

    ce.error_numb_nodes(m)
    ce.error_dist_vector(dist_vector, m)
    ce.error_alpha_kalofolias(alpha)
    ce.error_beta_kalofolias(beta)
    ce.error_gamma_kalofolias(gamma, beta, m)
    ce.error_epsilon(epsilon)
    ce.error_i_max(i_max)
    ce.error_weight_init(weight_init, m)
    ce.error_d_init(d_init, m)
    ce.error_positive_numerical_threshold(numerical_threshold)

    indices_i, indices_j = np.triu_indices(m, k=1)

    w = weight_init.copy()
    d = d_init.copy()

    for i in range(1, i_max + 1):

        w_prec = w
        d_prec = d

        y = w_prec - gamma * (
            2 * beta * w_prec
            + ic.multiply_S_transpose(d_prec, indices_i, indices_j)
        )

        y_ = d_prec + gamma * ic.multiply_S(
            w_prec, indices_i, indices_j, m
        )

        p = np.maximum(0, y - 2 * gamma * dist_vector)

        p_ = (y_ - np.sqrt(y_**2 + 4 * alpha * gamma)) / 2

        q = p - gamma * (
            2 * beta * p
            + ic.multiply_S_transpose(p_, indices_i, indices_j)
        )

        q_ = p_ + gamma * ic.multiply_S(
            p, indices_i, indices_j, m
        )

        w = w_prec - y + q
        d = d_prec - y_ + q_

        relative_w = np.linalg.norm(w - w_prec) / max(
            np.linalg.norm(w_prec), numerical_threshold
        )

        relative_d = np.linalg.norm(d - d_prec) / max(
            np.linalg.norm(d_prec), numerical_threshold
        )

        if relative_w < epsilon and relative_d < epsilon:
            return p

    raise RuntimeError("Kalofolias algorithm did not converge")


def algo_Dong_Al(
    dist_vector: NDArray[np.float64],
    alpha: float,
    weight_init: NDArray[np.float64],
    c_init: float,
    gamma: float,
    epsilon: float,
    i_max: int,
    numerical_threshold: float
) -> NDArray[np.float64]:

    m = int((1 + np.sqrt(1 + 8 * dist_vector.size)) / 2)

    ce.error_numb_nodes(m)
    ce.error_dist_vector(dist_vector, m)
    ce.error_alpha_dong(alpha)
    ce.error_gamma_dong(gamma, alpha, m)
    ce.error_epsilon(epsilon)
    ce.error_i_max(i_max)
    ce.error_weight_init(weight_init, m)
    ce.error_c_init(c_init)
    ce.error_positive_numerical_threshold(numerical_threshold)

    s = m

    indices_i, indices_j = np.triu_indices(m, k=1)

    w = weight_init.copy()
    c = c_init

    for i in range(1, i_max + 1):

        w_prec = w
        c_prec = c

        y = w_prec - gamma * (
            2 * alpha * (
                2 * w_prec + ic.multiply_S_transpose(
                    ic.multiply_S(w_prec, indices_i, indices_j, m),
                    indices_i, indices_j
                )
            ) + 2 * c_prec
        )

        y_ = c_prec + gamma * 2 * np.sum(w_prec)

        p = np.maximum(0, y - 2 * gamma * dist_vector)

        p_ = y_ - gamma * s

        q = p - gamma * (
            2 * alpha * (
                2 * p + ic.multiply_S_transpose(
                    ic.multiply_S(p, indices_i, indices_j, m),
                    indices_i, indices_j
                )
            ) + 2 * p_
        )

        q_ = p_ + gamma * 2 * np.sum(p)

        w = w_prec - y + q
        c = c_prec - y_ + q_

        relative_w = np.linalg.norm(w - w_prec) / max(
            np.linalg.norm(w_prec), numerical_threshold
        )

        relative_c = np.abs(c - c_prec) / max(
            np.abs(c_prec), numerical_threshold
        )

        constraint_error = np.abs(2 * np.sum(p) - s) / s

        if relative_w < epsilon and relative_c < epsilon and constraint_error < epsilon:
            return p

    raise RuntimeError("Dong algorithm did not converge")


def algo_knn(
    dist_vector: NDArray[np.float64],
    numb_nodes: int,
    k: int
) -> NDArray[np.float64]:

    if not 1 <= k < numb_nodes:
        raise ValueError("Invalid number of neighbors")

    dist_matrix = ic.build_weights_matrix(
        dist_vector, numb_nodes
    )

    np.fill_diagonal(dist_matrix, np.inf)

    neighbors = np.argsort(
        dist_matrix, axis=1, kind="stable"
    )[:, :k]

    weights_matrix = np.zeros(
        (numb_nodes, numb_nodes), dtype=np.float64
    )

    weights_matrix[
        np.arange(numb_nodes)[:, None], neighbors
    ] = 1.0

    weights_matrix = np.maximum(
        weights_matrix, weights_matrix.T
    )

    return ic.build_weights_vector(weights_matrix)