import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import correlate, periodogram

project_root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(project_root))

from src.energy import data_preparation as dp
from src.energy import missing_values as mv
from src.energy import temporal_diagnostic as td
from src.energy import stationarity_diagnostic as sd
from src.energy import multivariate_diagnostic as md


def check_mask(data_directory: Path, consumption: pd.DataFrame, mask: pd.DataFrame) -> None:

    source_path = data_directory / "electricity_cleaned.csv"
    if not source_path.is_file():
        source_path = data_directory / "electricity_cleaned.txt"
    original = mv.load_original_consumption(source_path, consumption)
    expected = mv.build_missing_mask(original, consumption).astype(bool)
    pd.testing.assert_frame_equal(mask, expected)
    if consumption.shape != (8736, 100) or mask.to_numpy().sum() != 1690:
        raise ValueError("Unexpected dimensions or missing count for this BDG2 subset")
    print("Mask: verified against official cleaned data")


def check_periodicity(consumption: pd.DataFrame, output_directory: Path) -> None:

    acf = pd.read_csv(output_directory / "autocorrelation.csv", index_col=0)
    spectrum = pd.read_csv(output_directory / "periodogram.csv", index_col=0)
    if not acf.columns.equals(consumption.columns) or not spectrum.columns.equals(consumption.columns):
        raise ValueError("Inconsistent periodicity columns")
    values = consumption.to_numpy()
    n = len(values)
    lags = np.arange(337)
    centered = values - values.mean(axis=0)
    reference = np.column_stack([
        correlate(column, column, method="fft")[n - 1 + lags] / np.sum(column**2)
        for column in centered.T
    ])
    frequencies, power = periodogram(values, fs=1.0, axis=0, detrend="constant", scaling="spectrum")
    power /= power.sum(axis=0)
    np.testing.assert_array_equal(acf.index, lags)
    np.testing.assert_allclose(spectrum.index, frequencies, atol=1e-14)
    np.testing.assert_allclose(acf, reference, atol=1e-12, rtol=1e-10)
    np.testing.assert_allclose(spectrum, power, atol=1e-12, rtol=1e-10)
    print("ACF and periodogram: independently verified with SciPy")


def check_decomposition(consumption: pd.DataFrame, mask: pd.DataFrame,
                        residuals: pd.DataFrame, output_directory: Path) -> None:

    statistics = pd.read_csv(output_directory / "decomposition_summary.csv", index_col="meter")
    time = np.linspace(-1, 1, len(consumption))
    index = consumption.index
    if not isinstance(index, pd.DatetimeIndex):
        raise TypeError("Consumption must have a DatetimeIndex")
    slots = (24 * index.day_of_week + index.hour).to_numpy(dtype=np.int64)
    designs = [np.column_stack((np.ones(len(time)), time, time**2))]
    for period in (24, 168):
        designs.append(np.column_stack((time, time**2, np.eye(period)[slots % period])))
    for meter in consumption.columns:
        values = consumption[meter].to_numpy()
        observed = ~mask[meter].to_numpy()
        y = values[observed]
        total = np.sum((y - y.mean())**2)
        errors = [total]
        for design in designs:
            coefficients = np.linalg.lstsq(design[observed], y, rcond=None)[0]
            fitted = design @ coefficients
            errors.append(np.sum((y - fitted[observed])**2))
        np.testing.assert_allclose(values - residuals[meter].to_numpy(), fitted, atol=1e-7, rtol=1e-10)
        columns = ["trend_fraction", "daily_increment", "weekly_increment"]
        np.testing.assert_allclose(statistics.loc[meter, columns].to_numpy(dtype=float),
                                   -np.diff(errors) / total, atol=1e-10)
        saved_r2 = statistics.loc[[meter], "r2"].to_numpy(dtype=np.float64)
        np.testing.assert_allclose(saved_r2, [1 - errors[-1] / total], atol=1e-10)
    print("Decomposition: 300 nested fits independently verified by direct least squares")


def check_multivariate(series: pd.DataFrame, mask: pd.DataFrame, series_type: str,
                       output_directory: Path) -> None:

    matrix = pd.read_csv(output_directory / f"correlation_{series_type}.csv", index_col=0)
    if not matrix.columns.equals(series.columns) or not matrix.index.equals(series.columns):
        raise ValueError("Inconsistent correlation matrix labels")
    values, missing = series.to_numpy(), mask.to_numpy()
    i, j = np.triu_indices(len(series.columns), k=1)
    reference = []
    for a, b in zip(i, j):
        observed = ~(missing[:, a] | missing[:, b])
        reference.append(np.corrcoef(values[observed, a], values[observed, b])[0, 1])
    np.testing.assert_allclose(matrix.to_numpy()[i, j], reference, atol=1e-11)
    complete = values[~missing.any(axis=1)]
    standardized = (complete - complete.mean(axis=0)) / complete.std(axis=0)
    singular_values = np.linalg.svd(standardized, compute_uv=False)
    variance = singular_values**2 / np.sum(singular_values**2)
    saved = pd.read_csv(output_directory / "pca_variance.csv")
    saved = saved[saved["series_type"] == series_type].sort_values("component")
    np.testing.assert_allclose(saved["variance_fraction"], variance, atol=1e-12)
    np.testing.assert_array_equal(saved["n_complete_rows"], len(complete))
    stability = pd.read_csv(output_directory / "correlation_stability.csv")
    stability = stability[(stability["series_type"] == series_type) & (stability["group"] == "all")]
    matrices = []
    for start in range(0, len(series), 672):
        block = series.iloc[start:start+672].mask(mask.iloc[start:start+672])
        matrices.append(block.corr().to_numpy())
    block_i = stability["block_i"].to_numpy(dtype=np.int64)
    block_j = stability["block_j"].to_numpy(dtype=np.int64)
    rms = stability["rms_difference"].to_numpy(dtype=np.float64)
    pair_counts = stability["n_pairs"].to_numpy(dtype=np.int64)
    for a, b, saved_rms, count in zip(block_i, block_j, rms, pair_counts):
        if not (1 <= a <= len(matrices) and 1 <= b <= len(matrices)):
            raise ValueError("Invalid block index")
        delta = matrices[int(a) - 1][i, j] - matrices[int(b) - 1][i, j]
        np.testing.assert_allclose(saved_rms, np.sqrt(np.mean(delta**2)), atol=1e-12)
        if count != len(i):
            raise ValueError("Incomplete block correlation matrix")
    print(f"{series_type}: correlations, PCA by SVD and block stability verified")


def compare_block_scales(consumption: pd.DataFrame, mask: pd.DataFrame,
                         output_directory: Path) -> None:

    blocks = pd.read_csv(output_directory / "block_statistics.csv")
    reference_std = consumption.mask(mask).std(ddof=0)
    blocks["mean_common"] = blocks["mean"] / blocks["meter"].map(reference_std)
    blocks["std_common"] = blocks["std"] / blocks["meter"].map(reference_std)
    ranges = blocks.groupby(["series_type", "meter"])[["mean_common", "std_common"]].agg(
        lambda values: values.max() - values.min()
    )
    print("Median block ranges using the original standard deviation for both series:")
    print(ranges.groupby("series_type").median().to_string())
    tests = pd.read_csv(output_directory / "stationarity_tests.csv")
    unaffected = mask.columns[~mask.any(axis=0)]
    subset = tests[tests["meter"].isin(unaffected)]
    print("Exploratory ADF/KPSS on meters without interpolation:")
    print(pd.crosstab(subset["outcome"], subset["series_type"]).to_string())


def run_audit() -> None:

    data_directory = project_root / "data" / "energy" / "data_raw"
    output_directory = project_root / "outputs" / "energy"
    consumption, _ = dp.load_data(data_directory)
    dp.validate_data(consumption)
    mask = td.load_missing_mask(project_root / "data" / "energy" / "data_interim" / "missing_mask.csv", consumption)
    residuals = sd.load_residuals(output_directory / "decomposition" / "residuals.csv", consumption)
    check_mask(data_directory, consumption, mask)
    check_periodicity(consumption, output_directory / "periodicity")
    check_decomposition(consumption, mask, residuals, output_directory / "decomposition")
    for name, series in (("original", consumption), ("residual", residuals)):
        check_multivariate(series, mask, name, output_directory / "multivariate")
    compare_block_scales(consumption, mask, output_directory / "stationarity")
    print("All numerical checks passed. This does not certify the statistical assumptions.")


if __name__ == "__main__":

    run_audit()
