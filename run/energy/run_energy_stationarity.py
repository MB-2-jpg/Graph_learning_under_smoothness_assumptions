import sys
from pathlib import Path

import pandas as pd

project_root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(project_root))

from src.energy import data_preparation as dp
from src.energy import temporal_diagnostic as td
from src.energy import stationarity_diagnostic as sd
from src.energy import plot_stationarity_diagnostic as plot


def run_stationarity(data_directory: Path, mask_path: Path, residual_path: Path,
                     output_directory: Path) -> None:

    consumption, metadata = dp.load_data(data_directory)
    dp.validate_data(consumption)
    mask = td.load_missing_mask(mask_path, consumption)
    residuals = sd.load_residuals(residual_path, consumption)

    blocks, tests = [], []
    for series_type, series in (("original", consumption), ("residual", residuals)):
        blocks.append(sd.block_statistics(series, mask, metadata, series_type, block_hours=672))
        tests.append(sd.stationarity_tests(series, metadata, series_type, adf_lags=7, kpss_lags=14))
    blocks = pd.concat(blocks, ignore_index=True)
    tests = pd.concat(tests, ignore_index=True)
    summary = sd.summarize_blocks(blocks)

    output_directory.mkdir(parents=True, exist_ok=True)
    blocks.to_csv(output_directory / "block_statistics.csv", index=False)
    summary.to_csv(output_directory / "stationarity_summary.csv", index=False)
    tests.to_csv(output_directory / "stationarity_tests.csv", index=False)
    plot.plot_block_statistics(blocks, output_directory)
    plot.plot_block_correlations(blocks, output_directory)
    plot.plot_stationarity_tests(tests, output_directory)

    print("Median block statistic ranges:")
    print(summary.groupby("series_type").median(numeric_only=True).to_string())
    print("Exploratory ADF/KPSS outcomes (daily means):")
    print(pd.crosstab(tests["outcome"], tests["series_type"]).to_string())
    print(f"Results saved in {output_directory}")


if __name__ == "__main__":

    data_directory = project_root / "data" / "energy" / "data_raw"
    mask_path = project_root / "data" / "energy" / "data_interim" / "missing_mask.csv"
    residual_path = project_root / "outputs" / "energy" / "decomposition" / "residuals.csv"
    output_directory = project_root / "outputs" / "energy" / "stationarity"

    run_stationarity(data_directory, mask_path, residual_path, output_directory)
