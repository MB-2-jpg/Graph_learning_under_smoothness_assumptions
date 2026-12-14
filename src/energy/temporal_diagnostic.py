from pathlib import Path

import numpy as np
import pandas as pd


def load_missing_mask(path: Path, consumption: pd.DataFrame) -> pd.DataFrame:

    mask = pd.read_csv(path, index_col="iso_slot")
    mask.index = pd.to_datetime(mask.index, format="%G-W%V-%u-%H", errors="raise")
    mask.index.name = consumption.index.name

    if not mask.index.equals(consumption.index) or not mask.columns.equals(consumption.columns):
        raise ValueError("Inconsistent missing mask alignment")
    if not mask.isin([0, 1]).all().all():
        raise ValueError("Missing mask must contain only 0 and 1")

    return mask.astype(bool)


def autocorrelation(consumption: pd.DataFrame, max_lag: int) -> pd.DataFrame:

    values = consumption.to_numpy(dtype=np.float64)
    n = len(values)
    if not 0 <= max_lag < n:
        raise ValueError("Invalid maximum lag")

    centered = values - values.mean(axis=0)
    energy = np.sum(centered**2, axis=0)
    if np.any(energy <= 0):
        raise ValueError("Constant series")

    acf = np.empty((max_lag + 1, values.shape[1]))
    for lag in range(max_lag + 1):
        acf[lag] = np.sum(centered[:n-lag] * centered[lag:], axis=0) / energy

    return pd.DataFrame(acf, index=pd.Index(range(max_lag+1), name="lag_hours"), columns=consumption.columns)


def periodogram(consumption: pd.DataFrame) -> pd.DataFrame:

    values = consumption.to_numpy(dtype=np.float64)
    n = len(values)
    centered = values - values.mean(axis=0)
    power = np.abs(np.fft.rfft(centered, axis=0))**2 / n
    # One-sided power: do not double DC or the Nyquist bin.
    power[1:-1 if n % 2 == 0 else None] *= 2
    power[0] = 0
    total = power.sum(axis=0)
    if np.any(total <= 0):
        raise ValueError("Constant series")

    frequency = np.fft.rfftfreq(n, d=1.0)
    return pd.DataFrame(power / total, index=pd.Index(frequency, name="cycles_per_hour"), columns=consumption.columns)


def lag_correlation(values: np.ndarray, mask: np.ndarray, lag: int) -> tuple[float, int]:

    valid = ~(mask[:-lag] | mask[lag:])
    left, right = values[:-lag][valid], values[lag:][valid]
    if len(left) < 2 or left.std() == 0 or right.std() == 0:
        return np.nan, len(left)

    return float(np.corrcoef(left, right)[0, 1]), len(left)


def summarize_periodicity(consumption: pd.DataFrame, mask: pd.DataFrame, acf: pd.DataFrame,
                          spectrum: pd.DataFrame, metadata: pd.DataFrame,
                          periods: tuple[int, ...]) -> pd.DataFrame:

    statistics = pd.DataFrame(index=consumption.columns)
    statistics.index.name = "meter"
    statistics["site_id"] = metadata.loc[consumption.columns, "site_id"]
    statistics["missing_rate"] = mask.mean(axis=0)
    frequencies = spectrum.index.to_numpy()
    resolution = frequencies[1] - frequencies[0]
    statistics["dominant_period_hours"] = 1 / spectrum.iloc[1:].idxmax(axis=0)

    for period in periods:
        statistics[f"acf_{period}h"] = acf.loc[period]
        band = np.abs(frequencies - 1 / period) <= 1.01 * resolution
        statistics[f"power_{period}h"] = spectrum.loc[band].sum(axis=0)
        full, observed, counts = [], [], []

        for meter in consumption.columns:
            values = consumption[meter].to_numpy()
            missing = mask[meter].to_numpy()
            full_corr, _ = lag_correlation(values, np.zeros(len(values), dtype=bool), period)
            observed_corr, count = lag_correlation(values, missing, period)
            full.append(full_corr)
            observed.append(observed_corr)
            counts.append(count)

        statistics[f"lag_corr_full_{period}h"] = full
        statistics[f"lag_corr_observed_{period}h"] = observed
        statistics[f"observed_pairs_{period}h"] = counts
        statistics[f"abs_delta_{period}h"] = np.abs(np.array(full) - np.array(observed))

    return statistics
