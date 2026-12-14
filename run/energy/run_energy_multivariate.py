import sys
from pathlib import Path

import pandas as pd

project_root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(project_root))

from src.energy import data_preparation as dp
from src.energy import temporal_diagnostic as td
from src.energy import stationarity_diagnostic as sd
from src.energy import multivariate_diagnostic as md
from src.energy import plot_multivariate_diagnostic as plot


def run_multivariate(data_directory: Path, mask_path: Path, residual_path: Path,
                     output_directory: Path) -> None:

    consumption, metadata = dp.load_data(data_directory)
    dp.validate_data(consumption)
    mask = td.load_missing_mask(mask_path, consumption)
    residuals = sd.load_residuals(residual_path, consumption)
    selected_pairs = md.select_meter_pairs(consumption, metadata)
    matrices, pairs, variance, cross, stability = {}, [], [], [], []
    for name, series in (("original", consumption), ("residual", residuals)):
        matrices[name] = md.correlation_matrix(series, mask)
        pairs.append(md.pair_statistics(series, mask, metadata, name))
        variance.append(md.pca_variance(series, mask, name))
        cross.append(md.cross_correlation(series, mask, selected_pairs, name, max_lag=48))
        stability.append(md.correlation_stability(series, mask, metadata, name, block_hours=672))
    pairs = pd.concat(pairs, ignore_index=True)
    variance = pd.concat(variance, ignore_index=True)
    cross = pd.concat(cross, ignore_index=True)
    stability = pd.concat(stability, ignore_index=True)

    output_directory.mkdir(parents=True, exist_ok=True)
    for name, matrix in matrices.items():
        matrix.to_csv(output_directory / f"correlation_{name}.csv")
    pairs.to_csv(output_directory / "pair_statistics.csv", index=False)
    variance.to_csv(output_directory / "pca_variance.csv", index=False)
    cross.to_csv(output_directory / "cross_correlations.csv", index=False)
    stability.to_csv(output_directory / "correlation_stability.csv", index=False)
    plot.plot_correlations(matrices, metadata, output_directory)
    plot.plot_pair_statistics(pairs, output_directory)
    plot.plot_pca(variance, output_directory)
    plot.plot_cross_correlations(cross, output_directory)
    plot.plot_stability(stability, output_directory)

    print("Pairwise correlations (same_site=True means within-site):")
    print(pairs.groupby(["series_type", "same_site"])["correlation"].agg(["count", "mean", "median"]).to_string())
    print("Sensitivity to interpolation:")
    print(pairs.groupby("series_type")["abs_delta"].agg(["mean", "max"]).to_string())
    print("PCA (complete observed rows only):")
    print(variance.loc[variance["component"].isin([1, 5, 10, 20]),
                       ["series_type", "component", "cumulative_fraction", "n_complete_rows"]].to_string(index=False))
    print("Correlation stability (distinct pairs of blocks):")
    print(stability.loc[stability["block_i"] < stability["block_j"]].groupby(
        ["series_type", "group"])["rms_difference"].agg(["mean", "max"]).to_string())
    print(f"Results saved in {output_directory}")


if __name__ == "__main__":

    data_directory = project_root / "data" / "energy" / "data_raw"
    mask_path = project_root / "data" / "energy" / "data_interim" / "missing_mask.csv"
    residual_path = project_root / "outputs" / "energy" / "decomposition" / "residuals.csv"
    output_directory = project_root / "outputs" / "energy" / "multivariate"

    run_multivariate(data_directory, mask_path, residual_path, output_directory)
