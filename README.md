# Graph_learning_under_smoothness_assumptions
This repo is dedicated for the implemenation and analysis of the paper "How to learn a graph from smooth signals” by  Vassilis Kalofolias (2016) .
It reproduces the paper's experiments and extends the model to multivariate time series.

## Layout

| path | content |
|---|---|
| `src/common/` | Algorithm 1 (model 12) and Algorithm 2 (Dong et al.), metrics, plotting helpers |
| `src/artificial/`, `src/real/`, `run/`, `config/` | pipelines of sections 6.1 and 6.2 |
| `src/real/smart_meters.py` | time-series loaders, priors, online and multi-window solvers (notebooks 11–15) |
| `src/real/build_bdg2_subset.py` | builds the BDG2 subset from the raw BDG2 files |
| `data/` | artificial data, USPS / MNIST / COIL-20, time series in `data/real/extension/` |
| `outputs/`, `reports/` | generated figures and tables (git-ignored) |
| `docs/report/`, `docs/slides/` | report (LaTeX) and slides (Beamer, `latexmk -xelatex presentation.tex`) |

## Notebooks

| notebook | content | data | runtime |
|---|---|---|---|
| `Optimizatioon_Algorithm_FW_BW_FW` | Algorithm 1 on toy graphs | toy | < 1 min |
| `05` | section 6.1, Tables 2 and 4 | artificial | ≈ 17 min (16 cores) |
| `06` | section 6.2, appendix C.1 | USPS, MNIST, COIL-20 | ≈ 35 min (Colab T4 GPU) |
| `10` | model (12) on load curves, DTW, noise, clustering, restoration | GoiEner | — |
| `11` | priors on the graph, online updates | GoiEner, BDG2 | ≈ 6 min (16 cores) |
| `12` | one graph per time segment vs one graph | GoiEner, BDG2 | ≈ 50 min (16 cores) |
| `13` | anomalies of one meter: ‖Z∘W‖ vs matrix profile | GoiEner, BDG2 | ≈ 7 min (16 cores) |
| `14` | time-varying smoothness ($\beta_t$ prior), confidence-weighted distances | synthetic, GoiEner, BDG2, METR-LA | ≈ 30 min (16 cores) |
| `15` | piecewise-constant graphs, joint segmentation (fused $\ell_1$) | synthetic, GoiEner, BDG2, METR-LA | ≈ 10 min (16 cores) |
| `16` | cleaning every meter (ML for time series, lecture 4: outliers, missing samples, detrending, denoising); $Z$ raw vs cleaned, Euclidean vs DTW | GoiEner, BDG2 | ≈ 2 min (16 cores) |

## Time-series data (`data/real/extension/`)

* **GoiEner**: 100 shops (CNAE 47), hourly load, 52 ISO weeks of 2021 (`goiener_2021_100_CNAE47_candidats.csv`).
* **BDG2**: 100 non-residential buildings from 5 sites, hourly electricity, 2017 (`bdg2/bdg2_2017_100_*.csv`). Built from
  [Building Data Genome 2](https://github.com/buds-lab/building-data-genome-project-2) by `src/real/build_bdg2_subset.py`;
  the raw files (175 MB) are not in git, their download URLs are in the script.
* **METR-LA**: 207 loop detectors, 5-min speeds, Mar–Jun 2012 (`metr_la/`): speeds `metr-la.h5`, road distances and sensor
  list from the [DCRNN repository](https://github.com/liyaguang/DCRNN). Needs `h5py`.

`pip install -r requirements.txt`; the notebooks find the repo root themselves.
