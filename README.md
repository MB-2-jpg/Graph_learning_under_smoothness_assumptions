# Graph Learning under Smoothness Assumptions

Time Series Machine Learning — reproduction and analysis of Vassilis Kalofolias, *How to learn a graph from smooth signals* (2016, arXiv:1601.02513).

The project reproduces graph-learning experiments on synthetic graphs and image datasets, and investigates hourly electricity consumption as a preparation for graph-based anomaly detection. The energy diagnostic is descriptive: it does not implement or validate the anomaly detector itself.

## Repository structure

```text
config/              # Synthetic and image experiment parameters
src/algorithms/       # Graph-learning algorithms
src/common/           # Shared numerical routines and evaluation metrics
src/artificial/       # Synthetic graphs, signals and experiments
src/real/             # Image data preparation, experiments and figures
src/energy/           # Electricity data diagnostics
run/artificial/       # Synthetic experiment entry points
run/real/             # Image experiment entry points
run/energy/           # Electricity diagnostic and audit entry points
data/                # Raw and prepared datasets (required locally)
experiments/         # Experiment manifests, checkpoints and numerical results
outputs/             # Generated figures and diagnostic tables
```

Run the following commands from the repository root. They use `python` from the active environment; on Windows, it can be replaced by `& 'C:\Python314\python.exe'` in PowerShell.

## Environment

The reference image campaign was run on Windows with Python 3.14.0. Its manifest records NumPy 2.4.5, SciPy 1.17.1, scikit-learn 1.10.0, Numba 0.68.1 and threadpoolctl 3.8.0. Additional dependencies used by the reproduction and diagnostic scripts are pandas, matplotlib, networkx, Pillow, a Parquet engine (e.g. pyarrow) and statsmodels.

For a new environment, install the dependencies before running the scripts:

```bash
python -m pip install numpy scipy scikit-learn numba threadpoolctl pandas matplotlib networkx Pillow pyarrow statsmodels
```

This command installs compatible available packages, not necessarily the exact reference environment. For an exact campaign resume, use the Python and dependency versions recorded in its manifest. The versions of the additional dependencies were not recorded in the image campaign manifest.

## 1. Synthetic experiments

The configuration in `config/artificial/` defines four graph families, three signal filters, 100 nodes, 1,000 signals, 10% noise and 20 repetitions per configuration. The experiments compare the baseline, Kalofolias and Dong methods against known synthetic graph weights.

```bash
python run/artificial/run_artificial_data_generation.py
python run/artificial/run_artificial_experiments.py
```

The generator creates `data/artificial/raw/` and refuses to overwrite an existing directory. If the complete dataset is already present, skip generation. If only a partial directory exists, preserve it separately before regenerating. The experiment configuration currently expects the dataset named `raw`.

Each experiment creates a new `experiments/artificial/experiment_N/` directory, with saved parameters, per-configuration JSON results and `results/summary.csv`. The reproduction was checked on a reduced integration test; the full archived synthetic campaign was not independently rerun or audited in full.

## 2. Image experiments

### Input data

Place the original datasets in the paths expected by `src/real/build_real_graphs.py`:

```text
data/real/USPS/data_raw/usps.arff
data/real/MNIST/data_raw/*.parquet
data/real/COIL20/data_raw/coil20.npz
```

The MNIST Parquet files must contain `image` (encoded image bytes) and `label` columns. The COIL20 NPZ must contain arrays `X` and `y`. The original files are required; these scripts do not download them automatically.

To prepare samples in a fresh data directory:

```bash
python run/real/run_real_data_preparation.py
```

The preparation creates a new `dataset_N` directory under each dataset's `data_interim/`. The experiment loader currently uses `dataset_1` explicitly. Preserve the original `dataset_1` samples to reproduce the reference campaign; do not overwrite them with newly generated samples. For an exact rerun, the sample SHA-256 hashes must match the manifest.

| Dataset | Sampling protocol | Samples |
| --- | --- | ---: |
| USPS | Ten imbalanced classes, 1,001 images | 1 |
| MNIST | Digits 1 and 2, 200 images per sample, three class-balance configurations | 120 |
| COIL20 | Twenty classes, imbalanced shifted-binomial class sizes | 20 |

### Run the reference protocol

Use the optimized runner in cold-start mode. The older `run_real_experiments.py` is retained as a legacy implementation, not as the entry point for the reference image campaign.

```bash
python run/real/validate_real_optimization.py --usps
python run/real/run_real_experiments_fast.py --workers 2 --cold-start
```

The validation script performs targeted numerical checks. The cold-start mode is required to match the reference protocol, regardless of whether a warm-start check passes. The full run is computationally intensive. A new numbered experiment directory is created, and the runner records the path.

To resume an interrupted reference campaign (replace the directory if needed):

```bash
python run/real/run_real_experiments_fast.py --workers 2 --cold-start --resume experiments/real/experiment_fast_1
```

The resume operation verifies the manifest against the current configuration, source hashes, input samples and environment. Do not edit the manifest to bypass a mismatch. Do not run multiple processes targeting the same campaign directory through separate launch commands.

The parameter grids are fixed in `src/real/grid_search.py`. The three methods are k-nearest neighbors, Kalofolias and Dong. The quantity called `density` in the code is the mean graph degree, not the fraction of all possible edges. Candidates are selected by distance to the target mean degree (tolerance ±0.5), independently of classification scores. Missing target matches are retained as unavailable results.

### Reproduce figures from saved results

```bash
python run/real/run_real_plots.py
```

This script currently reads `experiments/real/experiment_fast_1/` and writes `outputs/real/experiment_fast_1/`. For a different campaign, update `experiment_name` in the plotting script only. Restore the saved result JSON files and manifest before running; the COIL20 class-size figure additionally requires the original `sample_1.npz` and checks its SHA-256 hash.

The script exports both available-sample summaries and paired summaries (common samples across methods), as well as density coverage. Paired comparisons reduce the risk of comparing methods on different subsets of samples.

### Reference campaign and limitations

The reference campaign contains 141 samples and 17,625 graph candidates. Of 3,990 requested sample/method/degree combinations, 2,814 were matched and 1,176 were unavailable. All candidate numerical stopping checks passed, but finite optimization tolerances and nonzero optimality residuals remain. The saved results and six recorded source hashes were audited; a full independent rerun from the original image files was not performed. The exact original article's samples, random masks, some implementation conventions and numerical grids are not fully specified. The reproduction is therefore partial rather than an exact numerical replication.

## 3. Electricity consumption diagnostic

### Input data

The application uses a 100-meter subset of the Building Data Genome Project 2 (BDG2): 8,736 local hourly slots from ISO weeks 1–52 of 2017, across five sites (Bear, Fox, Hog, Rat and Robin). The reference data are in the [BDG2 repository](https://github.com/buds-lab/building-data-genome-project-2). The rule used to select the supplied 100 meters is not established by this diagnostic.

```text
data/energy/data_raw/bdg2_2017_100_electricity.csv
data/energy/data_raw/bdg2_2017_100_metadata.csv
data/energy/data_raw/electricity_cleaned.csv
```

The last file is the original BDG2 cleaned electricity table; `electricity_cleaned.txt` is also accepted as a fallback filename. Both are read as CSV. The supplied subset uses local calendar-hour labels, so across time zones these do not necessarily represent simultaneous physical instants.

### Run the diagnostic in order

```bash
python run/energy/run_energy_diagnostic.py
python run/energy/run_energy_missing_values.py
python run/energy/run_energy_periodicity.py
python run/energy/run_energy_decomposition.py
python run/energy/run_energy_stationarity.py
python run/energy/run_energy_multivariate.py
python run/energy/run_energy_audit.py
```

The missing-value script reconstructs the existing interpolation and rounding to verify the subset and generates `data/energy/data_interim/missing_mask.csv` (1 = originally missing in the cleaned source, 0 = observed in that source). It does not replace the input consumption data. The mask is not anomaly ground truth.

| Step | Outputs under `outputs/energy/` |
| --- | --- |
| Exploration | `exploration/`: descriptive statistics and representative consumption profiles |
| Periodicity | `periodicity/`: ACF, normalized periodograms and periodicity summaries |
| Decomposition | `decomposition/`: quadratic trend, daily/weekly profile diagnostics, residuals and explained-variation summary |
| Stationarity | `stationarity/`: 13 four-week block statistics, lag correlations, exploratory daily-mean ADF/KPSS tests |
| Multivariate | `multivariate/`: original/residual correlations, site comparisons, lagged correlations, normalized PCA and correlation stability |

The audit independently checks saved numerical results against direct least squares, SciPy, SVD and correlation calculations. Its expected final message is `All numerical checks passed. This does not certify the statistical assumptions.`

### Implications for anomaly detection

- The mask identifies 1,690 previously interpolated cells (0.193%); use it when evaluating detection performance. No additional outlier removal or denoising is applied.
- The descriptive decomposition explains 62.18% of the variation on average (in-sample, sequential reduction in squared errors). Residuals are diagnostic copies, not replacements for the raw series.
- Mean within-site Pearson correlation decreases from 0.459 to 0.292 after decomposition; between-site correlation decreases from 0.317 to 0.058. These are associations, not causal relationships.
- Standardization is appropriate for comparing relative consumption profiles, but the choice of detector preprocessing should be tested. For prospective detection, estimate scaling, seasonal profiles and graph weights using training data only; the full-year descriptive residuals are not leakage-free detector inputs. Existing interpolation may itself use future observations.
- Hourly stationarity is not established. Variation in correlation matrices motivates testing a fixed graph on separate time periods; it is not a formal graph-stationarity test. Evaluate graph smoothness and detection on data not used to learn the graph.

## References

- Kalofolias, V. (2016). *How to learn a graph from smooth signals*. Proceedings of AISTATS, PMLR 51, 920–929. [arXiv:1601.02513](https://arxiv.org/abs/1601.02513).
- Miller, C. et al. (2020). *The Building Data Genome Project 2, energy meter data from the ASHRAE Great Energy Predictor III competition*. Scientific Data 7, 368. [DOI](https://doi.org/10.1038/s41597-020-00712-x).
