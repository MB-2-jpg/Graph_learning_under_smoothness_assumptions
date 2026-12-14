import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import sys
import multiprocessing
import numpy as np
from importlib.metadata import version

project_root = Path(__file__).resolve().parents[2]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from src.real import experiment_preparation as ep
from src.real import grid_search as gs
from src.real.fast_experiments import atomic_json, run_sample


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as file:
        for chunk in iter(lambda: file.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def manifest(warm_start):
    extensions = json.loads((project_root / 'config' / 'real' / 'experiment_parameters.json').read_text(encoding='utf-8'))
    if any(value is not None for value in extensions.values()):
        raise ValueError('Extensions must remain disabled for reproduction')
    directories = ep.get_dataset_directories()
    samples = {}
    tasks = []
    seed = 42
    for dataset_index, (dataset, directory) in enumerate(directories.items()):
        directory = Path(directory)
        names = ep.get_sample_names(directory)
        expected = {'USPS': 1, 'MNIST': 120, 'COIL20': 20}[dataset]
        if len(names) != expected:
            raise ValueError(f'{dataset}: expected {expected} samples, got {len(names)}')
        samples[dataset] = {'directory': str(directory.relative_to(project_root)), 'files': {}}
        for sample_index, sample in enumerate(names):
            sample_seed = seed + 100000 * dataset_index + sample_index
            samples[dataset]['files'][sample] = digest(directory / f'{sample}.npz')
            tasks.append((dataset, str(directory), sample, sample_seed))
    sources = ['src/real/fast_numerics.py', 'src/real/fast_experiments.py', 'src/real/grid_search.py', 'src/real/experiment_preparation.py', 'src/common/interim_calcul.py', 'run/real/run_real_experiments_fast.py']
    config = {
        'protocol': 'real_images_fast_v1', 'seed': seed,
        'sample_seed_rule': '42 + 100000 * dataset_index + sample_index; separate RNG for masks and each algorithm',
        'extensions': extensions, 'warm_start': warm_start, 'samples': samples,
        'grid': {key: value.tolist() for key, value in gs.build_parameter_grids().items()},
        'optimization': gs.get_optimization_parameters(),
        'density': {key: {'targets': np.asarray(gs.get_density_parameters(key)[0]).tolist(), 'tolerance': gs.get_density_parameters(key)[1]} for key in directories},
        'label_propagation': {key: list(ep.get_label_propagation_parameters(key)) for key in directories},
        'versions': {key: version(key) for key in ['numpy', 'scipy', 'scikit-learn', 'numba', 'threadpoolctl']},
        'python': sys.version,
        'source_sha256': {name: digest(project_root / name) for name in sources}
    }
    return config, tasks


def new_directory():
    parent = project_root / 'experiments' / 'real'
    parent.mkdir(parents=True, exist_ok=True)
    i = 1
    while True:
        experiment = parent / f'experiment_fast_{i}'
        try:
            experiment.mkdir()
            return experiment
        except FileExistsError:
            i += 1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers', type=int, default=min(2, os.cpu_count() or 1))
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--cold-start', action='store_true')
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('--workers must be positive')
    warm = not args.cold_start
    config, tasks = manifest(warm)
    if args.resume is not None:
        experiment = args.resume.resolve()
        original = json.loads((experiment / 'parameters.json').read_text(encoding='utf-8'))
        if original != config:
            raise ValueError('Resume refused: configuration, code, environment or input samples changed')
    else:
        experiment = new_directory()
        atomic_json(experiment / 'parameters.json', config)
    print(f'Experiment: {experiment}', flush=True)
    pending = [task for task in tasks if not (experiment / 'results' / task[0] / f'{task[2]}.json').exists()]
    completed = len(tasks) - len(pending)
    for dataset in dict.fromkeys(task[0] for task in pending):
        batch = [task for task in pending if task[0] == dataset]
        if len(batch) == 1 or args.workers == 1:
            for dataset, directory, sample, seed in batch:
                run_sample(dataset, directory, sample, experiment, seed, warm)
                completed += 1
                print(f'Completed {completed}/{len(tasks)}: {dataset}/{sample}', flush=True)
        else:
            with ProcessPoolExecutor(max_workers=min(args.workers, len(batch))) as pool:
                futures = [pool.submit(run_sample, ds, directory, sample, experiment, seed, warm) for ds, directory, sample, seed in batch]
                for future in as_completed(futures):
                    ds, sample, _ = future.result()
                    completed += 1
                    print(f'Completed {completed}/{len(tasks)}: {ds}/{sample}', flush=True)
    print(f'Experiment completed: {experiment}', flush=True)


if __name__ == '__main__':
    multiprocessing.freeze_support()
    main()
