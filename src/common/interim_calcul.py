import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from numpy.typing import NDArray
from pathlib import Path
from typing import Optional, cast
from scipy.sparse.csgraph import connected_components
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import splu
from sklearn.metrics.cluster import contingency_matrix

from src.artificial import control_errors as ce


def generate_nodes_type_1(numb_nodes: int, law: np.random.Generator) -> NDArray[np.float64]:
    ce.error_numb_nodes(numb_nodes)
    ce.error_generator(law)

    signals_matrix_1 = law.uniform(0, 1, size=(numb_nodes,2))

    return signals_matrix_1


def generate_nodes_type_2(numb_nodes: int, alpha: float, law: np.random.Generator) -> NDArray[np.float64]:
    ce.error_numb_nodes(numb_nodes)
    ce.error_alpha(alpha)
    ce.error_generator(law)

    U = law.uniform(0, 1, size=numb_nodes)
    X1 = law.uniform(0, 1, size=numb_nodes)
    X2 = ( (1 + 5*alpha)**U - 1 ) / alpha
    signals_matrix_2 = np.column_stack((X1,X2))

    return signals_matrix_2


def generate_nodes_type_3(numb_nodes: int, c: float, law: np.random.Generator) -> int:
    p = c/numb_nodes
    X = law.binomial(1, p)

    return int(X)


def compute_dist_vector(signals_matrix: NDArray[np.float64]) -> NDArray[np.float64]:

    squared_norms = np.sum(signals_matrix**2, axis=1)

    dist_matrix = squared_norms[:, None] + squared_norms[None, :] - 2.0 * (signals_matrix @ signals_matrix.T)

    np.maximum(dist_matrix, 0.0, out=dist_matrix)

    indices = np.triu_indices(signals_matrix.shape[0], k=1)

    return dist_matrix[indices]


def normalize_dist_vector(
    dist_vector: NDArray[np.float64]
) -> NDArray[np.float64]:

    maximum = np.max(dist_vector)

    if maximum <= 0:
        raise ValueError("Invalid maximum distance")

    return dist_vector / maximum


def build_weights_matrix(weights_vector: NDArray[np.float64], numb_nodes: int) -> NDArray[np.float64]:

    weights_matrix = np.zeros((numb_nodes, numb_nodes), dtype=np.float64)

    indices = np.triu_indices(numb_nodes, k=1)

    weights_matrix[indices] = weights_vector
    weights_matrix = weights_matrix + weights_matrix.T

    return weights_matrix


def build_weights_vector(weights_matrix: NDArray[np.float64]) -> NDArray[np.float64]:

    indices = np.triu_indices(weights_matrix.shape[0], k=1)

    return weights_matrix[indices]


def gaussian_weights(signals_matrix: NDArray[np.float64], sigma: float) -> NDArray[np.float64]:
    ce.error_sigma(sigma)

    m = signals_matrix.shape[0]

    dist_vector = compute_dist_vector(signals_matrix)
    dist_matrix = build_weights_matrix(dist_vector, m)

    weights_matrix = np.exp(-dist_matrix / (2 * sigma**2))
    np.fill_diagonal(weights_matrix, 0)

    return weights_matrix


def weight_threshold_graph_type_2(weights_matrix: NDArray[np.float64]) -> float:
    lst_max = []
    m = np.shape(weights_matrix)[0]
    for i in range(m):
        lst_max.append(max(weights_matrix[i,:]))

    weight_boundary = min(lst_max)

    ce.error_adaptive_threshold(weight_boundary)

    return weight_boundary


def build_graph_struct_interim(signals_matrix: NDArray[np.float64], weights_matrix: NDArray[np.float64], weight_threshold: float) -> nx.Graph:
    ce.error_weight_threshold(weight_threshold)

    m = np.shape(signals_matrix)[0]
    lst_node_labels = [f"S{i}" for i in range(1, m+1)]
    G_interim = nx.Graph()
    G_interim.add_nodes_from(lst_node_labels)
    graph_struct = dict(zip(lst_node_labels, signals_matrix))
            
    for i in range(len(graph_struct)):
        for j in range(i+1, len(graph_struct)):
            if weights_matrix[i, j] > 0 and weights_matrix[i, j] >= weight_threshold:
                G_interim.add_edge(f"S{i+1}", f"S{j+1}", weight=weights_matrix[i, j])

    return G_interim


def display_graph_struct_interim(G: nx.Graph, pos: dict, font_size: int, node_size: int, file_name: str) -> None:
    ce.error_font_size(font_size)
    ce.error_node_size(node_size)
    ce.error_file_name(file_name)

    lst_weights = [G[i][j]["weight"] for i, j in G.edges()]
    plt.figure(figsize=(10,7))
    nx.draw_networkx_nodes(G, pos, node_color="skyblue", node_size=node_size)
    nx.draw_networkx_labels(G, pos, font_size=font_size)
    edges = nx.draw_networkx_edges(G, pos, edge_color=lst_weights, width=lst_weights, edge_cmap=plt.get_cmap("coolwarm"))

    if isinstance(edges, LineCollection):
        plt.colorbar(edges, ax=plt.gca(), label="Poids des arêtes")

    plt.axis("off")

    output_directory = Path(__file__).resolve().parent.parent / "outputs" / "artificial_graphs"
    output_directory.mkdir(parents=True, exist_ok=True)
    
    plt.savefig(output_directory / f"{file_name}.png", dpi=300, bbox_inches="tight")
    plt.show()


def laplacian(weights_matrix: NDArray[np.float64]) -> NDArray[np.float64]:
    
    return np.diag(weights_matrix.sum(1)) - weights_matrix


def normalized_laplacian(weights_matrix: NDArray[np.float64]) -> NDArray[np.float64]:
    nrm = np.linalg.norm(laplacian(weights_matrix), 2)

    ce.error_laplacian_norm(nrm)

    return (weights_matrix / nrm) if nrm > 0 else weights_matrix.copy()


def spectrum(
    weights_matrix: NDArray[np.float64],
    numerical_threshold: float
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:

    eigenvalues, eigenvectors = np.linalg.eigh(
        laplacian(weights_matrix)
    )

    spectral_threshold = max(
        numerical_threshold,
        np.finfo(np.float64).eps
        * weights_matrix.shape[0]
        * np.max(np.abs(eigenvalues))
    )

    ce.error_eigenvalues(eigenvalues, spectral_threshold)

    return np.clip(eigenvalues, 0.0, None), eigenvectors


def multiply_S(
    weights_vector: NDArray[np.float64],
    i: NDArray[np.int64],
    j: NDArray[np.int64],
    numb_nodes: int
) -> NDArray[np.float64]:

    return (np.bincount(i, weights=weights_vector, minlength=numb_nodes)+ np.bincount(j, weights=weights_vector, minlength=numb_nodes)).astype(np.float64, copy=False)

def multiply_S_transpose(
    vector: NDArray[np.float64],
    i: NDArray[np.int64],
    j: NDArray[np.int64]
) -> NDArray[np.float64]:

    return vector[i] + vector[j]


def clustering_error(
    labels: NDArray[np.int64],
    predicted_labels: NDArray[np.int64]
) -> float:

    matrix = cast(
        NDArray[np.int64],
        contingency_matrix(labels, predicted_labels, sparse=False)
    )

    rows, columns = linear_sum_assignment(
        matrix, maximize=True
    )

    numb_correct = matrix[rows, columns].sum()

    return float(1 - numb_correct / labels.size)


def get_classifiable_nodes(
    weights_matrix: NDArray[np.float64],
    known_mask: NDArray[np.bool_]
) -> NDArray[np.bool_]:

    _, components = connected_components(
        weights_matrix > 0,
        directed=False
    )

    known_components = np.unique(
        components[known_mask]
    )

    return np.isin(components, known_components)


def label_propagation(
    weights_matrix: NDArray[np.float64],
    labels: NDArray[np.int64],
    known_mask: NDArray[np.bool_]
) -> NDArray[np.int64]:

    classes = np.unique(labels)

    classifiable_mask = get_classifiable_nodes(
        weights_matrix, known_mask
    )

    known_indices = np.flatnonzero(known_mask)

    unknown_indices = np.flatnonzero(
        ~known_mask & classifiable_mask
    )

    predicted_labels = np.full(
        labels.size, -1, dtype=np.int64
    )

    predicted_labels[known_indices] = labels[known_indices]

    if unknown_indices.size == 0:
        return predicted_labels

    L = csr_matrix(laplacian(weights_matrix))

    L_UU = L[unknown_indices][:, unknown_indices]
    L_UK = L[unknown_indices][:, known_indices]

    F_K = (
        labels[known_indices, None] == classes[None, :]
    ).astype(np.float64)

    F_U = splu(L_UU.tocsc()).solve(-L_UK @ F_K)

    predicted_labels[unknown_indices] = classes[
        np.argmax(F_U, axis=1)
    ]

    return predicted_labels


def label_propagation_error(
    labels: NDArray[np.int64],
    predicted_labels: NDArray[np.int64],
    known_mask: NDArray[np.bool_]
) -> tuple[float, float]:

    unknown_mask = ~known_mask

    classifiable_mask = unknown_mask & (predicted_labels != -1)

    unclassifiable_mask = unknown_mask & (predicted_labels == -1)

    miss_rate = (
        float(np.mean(
            predicted_labels[classifiable_mask]
            != labels[classifiable_mask]
        ))
        if np.any(classifiable_mask)
        else float("nan")
    )

    unclassifiable_rate = float(
        np.count_nonzero(unclassifiable_mask)
        / np.count_nonzero(unknown_mask)
    )

    return miss_rate, unclassifiable_rate


def embed_2d(signals_matrix: NDArray[np.float64], seed: int = 0) -> NDArray[np.float64]:
    from sklearn.manifold import TSNE
    numb_nodes = signals_matrix.shape[0]
    perplexity = float(min(30, max(5, (numb_nodes - 1) // 3)))
    return TSNE(n_components=2, init="pca", perplexity=perplexity,
                random_state=seed).fit_transform(signals_matrix)


def display_graph_scatter_interim(ax, weights_vector: NDArray[np.float64],
                                  coords: NDArray[np.float64],
                                  node_values: NDArray[np.float64], title: str,
                                  cmap: str = "tab10", rel_tol: float = 1e-6,
                                  vmin: Optional[float] = None,
                                  vmax: Optional[float] = None,
                                  edge_alpha: float = 0.30, node_size: int = 14):
    i, j = np.triu_indices(coords.shape[0], k=1)
    maximum = weights_vector.max() if weights_vector.size else 0.0
    keep = weights_vector > rel_tol * maximum if maximum > 0 else np.zeros_like(
        weights_vector, dtype=bool)

    if keep.any():
        segments = np.stack([coords[i[keep]], coords[j[keep]]], axis=1)
        widths = 1.6 * weights_vector[keep] / maximum
        ax.add_collection(LineCollection(list(segments), colors="0.45", linewidths=widths,
                                 alpha=edge_alpha, zorder=1))

    scatter = ax.scatter(coords[:, 0], coords[:, 1], c=node_values, cmap=cmap,
                         s=node_size, vmin=vmin, vmax=vmax, zorder=2,
                         edgecolors="none")
    ax.set_title(title, fontsize=10)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_aspect("equal")
    ax.autoscale_view()
    return scatter


