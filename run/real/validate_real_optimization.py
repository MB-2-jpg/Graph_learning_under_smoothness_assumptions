import argparse
from pathlib import Path
import sys
from time import perf_counter
import numpy as np
from threadpoolctl import threadpool_limits
from scipy.sparse import diags

project_root = Path(__file__).resolve().parents[2]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from src.real import experiment_preparation as ep
from src.real import grid_search as gs
from src.common import interim_calcul as ic
from src.real.fast_experiments import (solve_graph, graph_knn, graph_info,
    prepared_label_propagation, spectral_embedding, optimality_diagnostics)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--usps', action='store_true')
    args = parser.parse_args()
    directory = ep.get_dataset_directories()['MNIST']
    X, labels = ep.load_sample(directory, 'balanced_sample_1')
    z = ic.normalize_dist_vector(ic.compute_dist_vector(X))
    n = labels.size
    indices = np.triu_indices(n, k=1)
    settings = gs.get_optimization_parameters()
    grids = gs.build_parameter_grids()
    threshold = settings['numerical_threshold']
    rng = np.random.default_rng(42)
    with threadpool_limits(limits=1):
        distance = ic.build_weights_matrix(z, n)
        np.fill_diagonal(distance, np.inf)
        neighbors = np.argsort(distance, axis=1, kind='stable')[:, :25]
        for k in (1, 7, 25):
            old = gs.learn_graph('knn', z, n, k, settings)
            new = graph_knn(neighbors, k, n, indices)
            if not np.array_equal(old, new):
                raise AssertionError(f'kNN mismatch at k={k}')
        print('kNN: exact agreement', flush=True)
        warm_pass = True
        weights_for_eval = None
        for algorithm, first in [('kalofolias', 30), ('dong', 31)]:
            previous = None
            for position in (first, first + 1):
                parameter = float(grids[algorithm][position])
                start = perf_counter()
                reference = gs.learn_graph(algorithm, z, n, parameter, settings)
                reference_time = perf_counter() - start
                start = perf_counter()
                cold, dual, iterations = solve_graph(algorithm, z, n, parameter, settings)
                cold_time = perf_counter() - start
                error = np.linalg.norm(cold - reference) / max(np.linalg.norm(reference), threshold)
                cold_density = 2 * np.count_nonzero(cold > threshold) / n
                ref_density = 2 * np.count_nonzero(reference > threshold) / n
                print(f'{algorithm} {parameter:.6g}: reference={reference_time:.3f}s, compiled cold={cold_time:.3f}s, iterations={iterations}, rel_L2={error:.3g}, density delta={abs(cold_density-ref_density):.3g}', flush=True)
                if error > 1e-5 or abs(cold_density - ref_density) > 0.1:
                    raise AssertionError(f'Compiled cold-start parity failure: {algorithm}')
                if previous is not None:
                    start = perf_counter()
                    warm, warm_dual, warm_iter = solve_graph(algorithm, z, n, parameter, settings, previous)
                    warm_time = perf_counter() - start
                    warm_density = 2 * np.count_nonzero(warm > threshold) / n
                    warm_error = np.linalg.norm(warm - cold) / max(np.linalg.norm(cold), threshold)
                    cold_diag = optimality_diagnostics(algorithm, z, cold, dual, parameter, settings, n, indices)
                    warm_diag = optimality_diagnostics(algorithm, z, warm, warm_dual, parameter, settings, n, indices)
                    objective_error = abs(warm_diag['objective'] - cold_diag['objective']) / max(1.0, abs(cold_diag['objective']))
                    accepted = warm_error <= 0.05 and abs(warm_density-cold_density) <= 0.5 and objective_error <= 1e-3
                    warm_pass &= accepted
                    print(f'{algorithm} warm: {warm_time:.3f}s, iterations={warm_iter}, rel_L2={warm_error:.3g}, density delta={abs(warm_density-cold_density):.3g}, objective delta relative={objective_error:.3g}, pass={accepted}', flush=True)
                previous = (cold, dual)
                if algorithm == 'kalofolias':
                    weights_for_eval = cold
        W, degree, _, components = graph_info(weights_for_eval, n, indices, threshold)
        L = (diags(degree, format='csr') - W).tocsr()
        masks = ep.generate_label_masks(n, 0.1, 3, rng)
        ref = [ic.label_propagation_error(labels, ic.label_propagation(W.toarray(), labels, known), known) for known in masks]
        old_metrics = np.nanmean(np.asarray(ref), axis=0)
        new_metrics = prepared_label_propagation(L, components, labels, masks)
        if not np.allclose(old_metrics, new_metrics, equal_nan=True, atol=1e-12):
            raise AssertionError(f'Label propagation mismatch: {old_metrics} vs {new_metrics}')
        print('Label propagation: metrics agree for three masks', flush=True)
        k = int(np.unique(labels).size)
        E = spectral_embedding(L, k, threshold)
        lam, V = np.linalg.eigh(L.toarray())
        if np.max(np.abs(E.T @ E - np.eye(k))) > 1e-8:
            raise AssertionError('Spectral vectors are not orthonormal')
        if not np.allclose(np.sort(np.linalg.eigvalsh(E.T @ (L @ E))), lam[:k], atol=1e-10, rtol=1e-7):
            raise AssertionError('Spectral eigenvalues mismatch')
        print('Spectral embedding: smallest eigenvalues agree', flush=True)
        if args.usps:
            directory = ep.get_dataset_directories()['USPS']
            X_usps, y_usps = ep.load_sample(directory, 'sample_1')
            z_usps = ic.normalize_dist_vector(ic.compute_dist_vector(X_usps))
            beta = float(grids['kalofolias'][0])
            start = perf_counter()
            print(f'USPS: timing one cold Kalofolias solve, beta={beta:g}', flush=True)
            w_usps, d_usps, iterations = solve_graph('kalofolias', z_usps, y_usps.size, beta, settings)
            elapsed = perf_counter() - start
            _, degree_usps, count, _ = graph_info(w_usps, y_usps.size, np.triu_indices(y_usps.size, k=1), threshold)
            density = 2 * np.count_nonzero(w_usps > threshold) / y_usps.size
            print(f'USPS: {elapsed:.3f}s, iterations={iterations}, density={density:.4f}, isolated={np.count_nonzero(degree_usps == 0)}, components={count}', flush=True)
            if np.any(degree_usps <= 0):
                raise AssertionError('USPS validation produced isolated nodes')
        if warm_pass:
            print('VALIDATION_OK (limited MNIST test; not full validation)', flush=True)
        else:
            print('COLD_START_ONLY: warm start did not pass provisional parity checks; use --cold-start', flush=True)


if __name__ == '__main__':
    main()
