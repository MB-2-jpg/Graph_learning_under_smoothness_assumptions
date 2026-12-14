import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller, kpss
from statsmodels.tools.sm_exceptions import InterpolationWarning

from src.energy import temporal_diagnostic as td


def load_residuals(path: Path, consumption: pd.DataFrame) -> pd.DataFrame:

    residuals = pd.read_csv(path, index_col=0, parse_dates=True)
    if not residuals.index.equals(consumption.index) or not residuals.columns.equals(consumption.columns):
        raise ValueError("Inconsistent residual alignment")
    if not np.isfinite(residuals.to_numpy()).all():
        raise ValueError("Non-finite residuals")

    return residuals


def block_statistics(series: pd.DataFrame, mask: pd.DataFrame, metadata: pd.DataFrame,
                     series_type: str, block_hours: int) -> pd.DataFrame:

    if not mask.index.equals(series.index) or not mask.columns.equals(series.columns):
        raise ValueError("Inconsistent mask alignment")
    if len(series) % block_hours != 0:
        raise ValueError("Incomplete block")

    statistics = []
    for meter in series.columns:
        values = series[meter].to_numpy()
        missing = mask[meter].to_numpy(dtype=bool)
        observed = values[~missing]
        mean, std = observed.mean(), observed.std()
        if std <= 0:
            raise ValueError(f"Constant observed series: {meter}")

        for block, start in enumerate(range(0, len(values), block_hours), 1):
            end = start + block_hours
            block_values = values[start:end]
            block_mask = missing[start:end]
            valid = block_values[~block_mask]
            if len(valid) < 2:
                raise ValueError(f"Insufficient observations: {meter}, block {block}")
            item = {"meter": meter, "site_id": metadata.loc[meter, "site_id"],
                    "series_type": series_type, "block": block,
                    "start": series.index[start], "n_observed": len(valid),
                    "mean": valid.mean(), "std": valid.std(),
                    "mean_shift": (valid.mean() - mean) / std,
                    "std_ratio": valid.std() / std}
            for lag in (1, 24, 168):
                correlation, count = td.lag_correlation(block_values, block_mask, lag)
                item[f"corr_{lag}h"] = correlation
                item[f"pairs_{lag}h"] = count
            statistics.append(item)

    return pd.DataFrame(statistics)


def summarize_blocks(blocks: pd.DataFrame) -> pd.DataFrame:

    summary = []
    for (meter, series_type), group in blocks.groupby(["meter", "series_type"], sort=False):
        item = {"meter": meter, "site_id": group["site_id"].iloc[0], "series_type": series_type}
        for column in ("mean_shift", "std_ratio", "corr_1h", "corr_24h", "corr_168h"):
            item[f"{column}_range"] = group[column].max() - group[column].min()
        summary.append(item)

    return pd.DataFrame(summary)


def stationarity_tests(series: pd.DataFrame, metadata: pd.DataFrame,
                       series_type: str, adf_lags: int, kpss_lags: int) -> pd.DataFrame:

    # Daily aggregation keeps a regular grid, including previously interpolated values.
    daily = series.resample("D").mean()
    if not np.isfinite(daily.to_numpy()).all():
        raise ValueError("Incomplete daily series")
    results = []
    for meter in daily.columns:
        values = daily[meter].to_numpy()
        if values.std() <= 0:
            raise ValueError(f"Constant daily series: {meter}")
        adf = adfuller(values, maxlag=adf_lags, regression="c", autolag=None)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", InterpolationWarning)
            kp = kpss(values, regression="c", nlags=kpss_lags)
        bound = "none"
        if any(issubclass(w.category, InterpolationWarning) for w in caught):
            bound = "upper" if kp[1] <= 0.01 else "lower"
        reject_adf = adf[1] < 0.05
        reject_kpss = kp[1] < 0.05
        if reject_adf and not reject_kpss:
            outcome = "compatible"
        elif not reject_adf and reject_kpss:
            outcome = "nonstationary_evidence"
        elif reject_adf and reject_kpss:
            outcome = "both_reject"
        else:
            outcome = "neither_reject"
        results.append({"meter": meter, "site_id": metadata.loc[meter, "site_id"],
                        "series_type": series_type, "n_days": len(values),
                        "adf_statistic": adf[0], "adf_pvalue": adf[1], "adf_lags": adf[2],
                        "kpss_statistic": kp[0], "kpss_pvalue": kp[1], "kpss_lags": kp[2],
                        "kpss_pvalue_bound": bound, "outcome": outcome})

    return pd.DataFrame(results)
