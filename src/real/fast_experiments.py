from pathlib import Path
from time import perf_counter
import json
import os
import numpy as np
from scipy.linalg import eigh
from scipy.sparse import csr_matrix, diags
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import splu
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits

from src.common import interim_calcul as ic
from src.real import experiment_preparation as ep
from src.real import grid_search as gs
from src.real.fast_numerics import kalofolias_fbf, dong_fbf


def solve_graph(algorithm, z, n, parameter, settings, previous=None):
    if n < 2 or z.shape != (n * (n - 1) // 2,):
        raise ValueError('Invalid distance vector shape')
    z = np.ascontiguousarray(z, dtype=np.float64)
    ratio = settings['gamma_ratio']
    eps = settings['epsilon']
    imax = settings['i_max']
    tol = settings['numerical_threshold']
    if not (0 < ratio < 1 and eps > 0 and imax > 0 and tol > 0 and parameter > 0):
        raise ValueError('Invalid optimization settings')
    if algorithm == 'kalofolias':
        alpha = settings[algorithm]['alpha']
        beta = parameter
        if alpha <= 0:
            raise ValueError('Invalid alpha')
        gamma = ratio / (2 * beta + np.sqrt(2 * (n - 1)))
        w0 = np.full(z.size, settings[algorithm]['weight_init'], dtype=np.float64)
        d0 = np.full(n, settings[algorithm]['d_init'], dtype=np.float64)
        if previous is not None:
            w0, d0 = previous
        p, dual, iterations, converged = kalofolias_fbf(z, alpha, beta, w0, d0, gamma, eps, imax, tol)
    elif algorithm == 'dong':
        alpha = parameter
        gamma = ratio / (4 * alpha * n + 2 * np.sqrt(z.size))
        w0 = np.full(z.size, settings[algorithm]['weight_init'], dtype=np.float64)
        c0 = float(settings[algorithm]['c_init'])
        if previous is not None:
            w0, c0 = previous
        p, dual, iterations, converged = dong_fbf(z, alpha, w0, c0, gamma, eps, imax, tol, n)
    else:
        raise ValueError('Unknown algorithm')
    if not converged:
        raise RuntimeError(f'{algorithm} did not converge in {iterations} iterations')
    if not np.all(np.isfinite(p)) or not np.all(np.isfinite(dual)) or np.any(p < 0):
        raise RuntimeError(f'{algorithm} produced invalid weights or dual')
    return p, dual, iterations


def graph_knn(neighbors, k, n, indices):
    if not 1 <= k < n:
        raise ValueError('Invalid k')
    weights = np.zeros((n, n), dtype=np.float64)
    weights[np.arange(n)[:, None], neighbors[:, :k]] = 1.0
    weights = np.maximum(weights, weights.T)
    return weights[indices]


def graph_info(weights, n, indices, threshold):
    active = weights > threshold
    i, j = indices[0][active], indices[1][active]
    values = weights[active]
    W = csr_matrix((np.concatenate((values, values)),
                    (np.concatenate((i, j)), np.concatenate((j, i)))), shape=(n, n))
    degree = np.asarray(W.sum(axis=1)).ravel()
    count, components = connected_components(W, directed=False)
    return W, degree, count, components


def optimality_diagnostics(algorithm, z, weights, dual, parameter, settings, n, indices):
    i, j = indices
    degree = np.bincount(i, weights=weights, minlength=n) + np.bincount(j, weights=weights, minlength=n)
    if algorithm == 'kalofolias':
        alpha = settings[algorithm]['alpha']
        gradient = 2 * z + 2 * parameter * weights + dual[i] + dual[j]
        objective = 2 * np.dot(z, weights) - alpha * np.log(degree).sum() + parameter * np.dot(weights, weights)
        feasibility = float(np.max(np.abs(dual * degree + alpha)) / alpha)
        scale = max(1.0, float(2 * np.max(z)), float(2 * parameter * np.max(weights)), float(2 * np.max(np.abs(dual))))
    else:
        gradient = 2 * z + 2 * parameter * (2 * weights + degree[i] + degree[j]) + 2 * dual
        objective = 2 * np.dot(z, weights) + parameter * (2 * np.dot(weights, weights) + np.dot(degree, degree))
        feasibility = float(abs(2 * weights.sum() - n) / n)
        scale = max(1.0, float(2 * np.max(z)), float(2 * parameter * (2 * np.max(weights) + 2 * np.max(degree))), float(2 * abs(dual)))
    active = weights > 0
    stationarity = np.where(active, np.abs(gradient), np.maximum(-gradient, 0.0))
    return {'objective': float(objective), 'stationarity_residual_scaled': float(np.max(stationarity) / scale),
            'dual_degree_residual' if algorithm == 'kalofolias' else 'trace_constraint_residual': feasibility}


def grid_candidates(algorithm, z, n, grid, targets, tolerance, settings, tag='', warm_start=True):
    indices = np.triu_indices(n, k=1)
    threshold = settings['numerical_threshold']
    nearest = [None] * len(targets)
    diagnostics = []
    previous = None
    neighbors = None
    if algorithm == 'knn':
        matrix = ic.build_weights_matrix(z, n)
        np.fill_diagonal(matrix, np.inf)
        neighbors = np.argsort(matrix, axis=1, kind='stable')[:, :int(np.max(grid))]
    for parameter in grid:
        parameter = float(parameter)
        start = perf_counter()
        used_warm = warm_start and previous is not None and algorithm != 'knn'
        retried = False
        try:
            if algorithm == 'knn':
                weights = graph_knn(neighbors, int(parameter), n, indices)
                dual, iterations = None, 0
            else:
                try:
                    weights, dual, iterations = solve_graph(algorithm, z, n, parameter, settings, previous if used_warm else None)
                except RuntimeError:
                    if not used_warm:
                        raise
                    retried = True
                    weights, dual, iterations = solve_graph(algorithm, z, n, parameter, settings)
                if algorithm == 'kalofolias':
                    deg = np.bincount(indices[0], weights=weights, minlength=n) + np.bincount(indices[1], weights=weights, minlength=n)
                    if np.any(deg <= 0):
                        raise RuntimeError('Nonpositive raw degree for log-degree objective')
                    if np.any(np.bincount(indices[0][weights > threshold], minlength=n) + np.bincount(indices[1][weights > threshold], minlength=n) == 0):
                        raise RuntimeError('Isolated node after numerical threshold')
                previous = (weights, dual)
        except RuntimeError as error:
            seconds = perf_counter() - start
            diagnostics.append({'parameter': parameter, 'status': 'failed', 'reason': str(error), 'seconds': seconds, 'warm_start': used_warm, 'cold_retry': retried})
            print(f'{tag} {algorithm} {parameter:.6g}: {error} ({seconds:.2f}s)', flush=True)
            continue
        density = float(2 * np.count_nonzero(weights > threshold) / n)
        seconds = perf_counter() - start
        diagnostic = {'parameter': parameter, 'density': density, 'iterations': int(iterations), 'seconds': seconds, 'warm_start': used_warm, 'cold_retry': retried, 'status': 'success'}
        if algorithm != 'knn':
            diagnostic.update(optimality_diagnostics(algorithm, z, weights, dual, parameter, settings, n, indices))
        diagnostics.append(diagnostic)
        print(f'{tag} {algorithm} {parameter:.6g}: density={density:.3f}, iterations={iterations}, {seconds:.2f}s', flush=True)
        for k, target in enumerate(targets):
            gap = abs(density - target)
            if gap <= tolerance and (nearest[k] is None or gap < abs(nearest[k]['density'] - target)):
                nearest[k] = {'parameter': parameter, 'density': density, 'weights_vector': weights}
    return nearest, diagnostics


def prepared_label_propagation(L, components, labels, masks):
    classes = np.unique(labels)
    misses = []
    unclassifiable = []
    for known in masks:
        known = np.asarray(known, dtype=bool)
        K = np.flatnonzero(known)
        eligible = np.isin(components, np.unique(components[K]))
        U = np.flatnonzero(~known & eligible)
        predicted = np.full(labels.size, -1, dtype=np.int64)
        predicted[K] = labels[K]
        if U.size:
            F_K = (labels[K, None] == classes[None, :]).astype(np.float64)
            L_UU = L[U][:, U].tocsc()
            L_UK = L[U][:, K]
            F_U = splu(L_UU).solve(-L_UK @ F_K)
            predicted[U] = classes[np.argmax(F_U, axis=1)]
        miss, unclass = ic.label_propagation_error(labels, predicted, known)
        misses.append(miss)
        unclassifiable.append(unclass)
    finite = np.asarray(misses)[np.isfinite(misses)]
    return (float(np.mean(finite)) if finite.size else float('nan'), float(np.mean(unclassifiable)))


def spectral_embedding(L, k, threshold):
    dense = L.toarray()
    n = dense.shape[0]
    if k < n:
        eigenvalues, vectors = eigh(dense, subset_by_index=[0, k], driver='evr')
        scale = np.max(np.sum(np.abs(dense), axis=1))
        tol = max(threshold, np.finfo(np.float64).eps * n * scale)
        if eigenvalues[0] < -tol:
            raise ValueError('Negative Laplacian eigenvalue beyond numerical tolerance')
        if eigenvalues[k] - eigenvalues[k - 1] > tol:
            return vectors[:, :k]
    eigenvalues, vectors = np.linalg.eigh(dense)
    tol = max(threshold, np.finfo(np.float64).eps * n * np.max(np.abs(eigenvalues)))
    if eigenvalues[0] < -tol:
        raise ValueError('Negative Laplacian eigenvalue beyond numerical tolerance')
    return vectors[:, :k]


def evaluate_graph(weights, labels, masks, threshold, law, compute_clustering):
    n = labels.size
    indices = np.triu_indices(n, k=1)
    W, degree, count, components = graph_info(weights, n, indices, threshold)
    L = (diags(degree, format='csr') - W).tocsr()
    miss, unclass = prepared_label_propagation(L, components, labels, masks)
    metrics = {'density': float(W.nnz / n), 'numb_components': int(count),
               'numb_isolated_nodes': int(np.count_nonzero(degree == 0)),
               'miss_rate': miss, 'unclassifiable_rate': unclass}
    if compute_clustering:
        k = np.unique(labels).size
        embedding = spectral_embedding(L, k, threshold)
        errors = []
        for _ in range(100):
            seed = int(law.integers(0, 2**31 - 1))
            predictions = KMeans(n_clusters=k, n_init=1, random_state=seed).fit_predict(embedding)
            errors.append(ic.clustering_error(labels, predictions))
        metrics['clustering_error'] = float(np.mean(errors))
    return metrics


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    with temp.open('w', encoding='utf-8') as file:
        json.dump(value, file, indent=2, allow_nan=True)
        file.flush()
        os.fsync(file.fileno())
    temp.replace(path)


def run_sample(dataset, directory, sample, experiment, seed, warm_start=True):
    with threadpool_limits(limits=1):
        X, labels = ep.load_sample(Path(directory), sample)
        labels = np.asarray(labels, dtype=np.int64)
        n = labels.size
        z = ic.normalize_dist_vector(ic.compute_dist_vector(X))
        if not np.all(np.isfinite(z)) or np.any(z < 0):
            raise ValueError('Invalid normalized distances')
        label_proportion, repetitions = ep.get_label_propagation_parameters(dataset)
        masks = ep.generate_label_masks(n, label_proportion, repetitions, np.random.default_rng(np.random.SeedSequence([seed, 0])))
        targets, tolerance = gs.get_density_parameters(dataset)
        settings = gs.get_optimization_parameters()
        grids = gs.build_parameter_grids()
        tag = f'[{dataset}/{sample}]'
        all_results = []
        for algorithm_index, (algorithm, grid) in enumerate(grids.items()):
            checkpoint = Path(experiment) / 'checkpoints' / dataset / sample / f'{algorithm}.json'
            if checkpoint.exists():
                saved = json.loads(checkpoint.read_text(encoding='utf-8'))
                all_results.extend(saved['results'])
                print(f'{tag} {algorithm}: checkpoint loaded', flush=True)
                continue
            nearest, diagnostics = grid_candidates(algorithm, z, n, grid, targets, tolerance, settings, tag, warm_start)
            law = np.random.default_rng(np.random.SeedSequence([seed, 1, algorithm_index]))
            rows = []
            for target, result in zip(targets, nearest):
                row = {'dataset': dataset, 'sample': sample, 'algorithm': algorithm, 'target_density': float(target)}
                if result is None:
                    row['status'] = 'density_not_reached'
                else:
                    print(f'{tag} {algorithm}: evaluating target {target:g}', flush=True)
                    # Do not reuse stochastic clustering metrics across targets: preserve repetitions per target.
                    metrics = evaluate_graph(result['weights_vector'], labels, masks, settings['numerical_threshold'], law, dataset != 'MNIST')
                    row.update(parameter=result['parameter'], **metrics, status='success')
                rows.append(row)
            atomic_json(checkpoint, {'results': rows, 'grid_diagnostics': diagnostics})
            all_results.extend(rows)
        atomic_json(Path(experiment) / 'results' / dataset / f'{sample}.json', all_results)
        return dataset, sample, len(all_results)
