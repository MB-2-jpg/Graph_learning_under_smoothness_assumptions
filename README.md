# Graph_learning_under_smoothness_assumptions
Implementation and analysis of "How to learn a graph from smooth signals" (V. Kalofolias, AISTATS 2016): reproduction of the
paper's experiments, then change-point detection and single-component anomaly detection on real multivariate time series.

## Layout

| path | content |
|---|---|
| `src/common/` | Algorithm 1 (model 12) and Algorithm 2 (Dong et al.), metrics, plotting helpers |
| `src/artificial/`, `src/real/`, `run/`, `config/` | pipelines of sections 6.1 and 6.2 |
| `src/real/smart_meters.py` | time-series loaders, priors, online and multi-window solvers (notebooks 11–18) |
| `src/real/build_bdg2_subset.py`, `build_opportunity_subset.py` | build the BDG2 and Opportunity subsets from the raw files |
| `data/` | artificial data, USPS / MNIST / COIL-20, time series in `data/real/extension/` |
| `outputs/`, `reports/` | generated figures and tables (git-ignored) |
| `docs/report/`, `docs/slides/` | mini-project report (`mini_project_report.tex`, course template, 5 pages + appendix) slides (`mini_project_slides.tex`, Beamer metropolis) and a 10-minute talk script (`mini_project_script.tex`). Build: `tectonic <file>.tex` or `latexmk -xelatex <file>.tex` |

## Notebooks

| notebook | content | data | runtime |
|---|---|---|---|
| `diagnosis` | the three time-series datasets: missing values, group structure, drift of the relations, cycles and stationarity (BDG2 part after E. Azouaou) | GoiEner, BDG2, Opportunity | < 1 min |
| `Optimizatioon_Algorithm_FW_BW_FW` | Algorithm 1 on toy graphs | toy | < 1 min |
| `05` | section 6.1, Tables 2 and 4 | artificial | ≈ 17 min (16 cores) |
| `06` | section 6.2, appendix C.1 | USPS, MNIST, COIL-20 | ≈ 35 min (Colab T4 GPU) |
| `10` | model (12) on load curves, DTW, noise, clustering, restoration | GoiEner | ≈ 10 min (16 cores) |
| `11` | priors on the graph, online updates | GoiEner, BDG2 | ≈ 6 min (16 cores) |
| `12` | one graph per time segment vs one graph | GoiEner, BDG2 | ≈ 50 min (16 cores) |
| `13` | single-component anomalies (one meter against its graph neighbours): ‖Z∘W‖ vs matrix profile, anomalies injected into real meters | GoiEner, BDG2 | ≈ 7 min (16 cores) |
| `14` | time-varying smoothness ($\beta_t$ prior), confidence-weighted distances | GoiEner, BDG2 | ≈ 20 min (16 cores) |
| `15` | change points of the network, time-dependent structure: piecewise-constant graphs (total variation in time), weekly and daily graphs of meters, 2-second graphs of body-worn sensors; graph kernels between successive graphs (heat, Laplacian spectrum) as change signals | GoiEner, BDG2, Opportunity | ≈ 17 min (16 cores) |
| `16` | cleaning every meter (outliers, missing samples, detrending, denoising); signal models (averaged periodogram, trend + harmonic seasonality, stationarity tests, SSA, median filter); meters as graph signals (smoothness per hour, graph Fourier low-pass); $Z$ across all versions, Euclidean vs DTW; outliers by AR, AR + graph smoothness, multivariate AR | GoiEner, BDG2 | ≈ 4 min (16 cores) |
| `17` | change points of one component, constant graph: dynamic programming with an $\ell_2$ cost, with and without graph smoothness, smoothness of standardised deviations (correlation loss), vs the variable graph | GoiEner, BDG2 | ≈ 3 min (16 cores) |
| `18` | single-component hourly anomalies: multivariate AR vs univariate AR + graph prediction (neighbour interpolation) | GoiEner, BDG2 | ≈ 1 min |

## Time-series data (`data/real/extension/`)

* **GoiEner**: 100 shops (CNAE 47), hourly load, 52 ISO weeks of 2021 (`goiener_2021_100_CNAE47_candidats.csv`).
* **BDG2**: 100 non-residential buildings from 5 sites, hourly electricity, 2017 (`bdg2/bdg2_2017_100_*.csv`). Built from
  [Building Data Genome 2](https://github.com/buds-lab/building-data-genome-project-2) by `src/real/build_bdg2_subset.py`;
  the raw files (175 MB) are not in git, their download URLs are in the script.
  `bdg2/bdg2_2017_100_missing_mask.csv` (E. Azouaou): 1 for the 1,690 cells interpolated in the BDG2 source, excluded from the
  anomaly injections and scores (notebooks 13, 18).
* **Opportunity**: subject 1 of the OPPORTUNITY activity-recognition dataset (Roggen et al. 2010, UCI, CC BY 4.0), 5 recordings
  of daily activities; dynamic acceleration magnitude of 9 body-worn sensors at 15 Hz and the posture / activity labels
  (`opportunity/opportunity_s1_adl.npz`, 3 MB). Built by `src/real/build_opportunity_subset.py` from the raw `S1-ADL*.dat` files
  (not in git, download URL in the script).

## Running

`pip install -r requirements.txt`, then open or execute any notebook (`jupyter nbconvert --to notebook --execute --inplace <nb>`);
each one finds the repo root, loads its data from `data/` and is independent of the others. All time-series data are in git
except the raw BDG2 files, only needed to rebuild the subset.

| report section | notebooks |
|---|---|
| data, preprocessing | `diagnosis`, `16` (cleaning, $Z$ raw vs cleaned, Euclidean vs DTW), `10` |
| change points (multivariate time series) | `17` (one component, constant graph), `15` (network, time-dependent structure) |
| single-component anomalies (multivariate time series) | `13` (one meter, one day), `18` (one meter, a few hours), `16` section 4 |
| appendix | `05`, `06` (article), `11` (priors, online updates), `12` (segment graphs), `14` (time-varying smoothness) |
