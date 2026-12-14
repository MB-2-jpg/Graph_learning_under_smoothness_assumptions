import numpy as np
import pandas as pd
from numpy.typing import NDArray


def fit_trend_and_profile(values: NDArray[np.float64], time_basis: NDArray[np.float64],
                          slots: NDArray[np.int64], observed: NDArray[np.bool_],
                          period: int) -> tuple[NDArray[np.float64], NDArray[np.float64]]:

    groups = slots[observed] % period
    y = values[observed]
    basis = time_basis[observed]
    counts = np.bincount(groups, minlength=period)
    if np.any(counts == 0):
        raise ValueError("A seasonal slot has no observed values")

    y_means = np.bincount(groups, weights=y, minlength=period) / counts
    basis_means = np.column_stack([
        np.bincount(groups, weights=column, minlength=period) / counts
        for column in basis.T
    ])

    # Remove group means to estimate trend jointly with seasonal fixed effects.
    coefficients, _, rank, _ = np.linalg.lstsq(
        basis - basis_means[groups], y - y_means[groups], rcond=None
    )
    if rank != time_basis.shape[1]:
        raise ValueError("Trend basis is not identifiable")

    profile = y_means - basis_means @ coefficients
    level = profile.mean()
    trend = level + time_basis @ coefficients

    return trend, profile - level


def decompose_series(consumption: pd.DataFrame, mask: pd.DataFrame,
                     metadata: pd.DataFrame) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:

    if not mask.index.equals(consumption.index) or not mask.columns.equals(consumption.columns):
        raise ValueError("Inconsistent missing mask alignment")

    index = consumption.index
    if not isinstance(index, pd.DatetimeIndex):
        raise TypeError("Consumption index must be a DatetimeIndex")
    slots = (24 * index.day_of_week + index.hour).to_numpy(dtype=np.int64)
    time = np.linspace(-1, 1, len(index))
    time_basis = np.column_stack((time, time**2))
    components: dict[str, pd.DataFrame] = {name: pd.DataFrame(index=index, columns=consumption.columns, dtype=float)
                  for name in ("trend", "daily", "weekly", "residual")}
    statistics = []

    for column, meter in enumerate(consumption.columns):
        values = consumption.iloc[:, column].to_numpy(dtype=np.float64)
        observed = ~mask.iloc[:, column].to_numpy(dtype=bool)
        y = values[observed]
        total = np.sum((y - y.mean())**2)
        if total <= 0:
            raise ValueError(f"Constant observed series: {meter}")

        errors = [total]
        fits = {period: fit_trend_and_profile(values, time_basis, slots, observed, period)
                for period in (1, 24, 168)}
        for period, (trend, profile) in fits.items():
            fitted = trend + profile[slots % period]
            errors.append(np.sum((values[observed] - fitted[observed])**2))

        trend, profile = fits[168]
        daily_profile = profile.reshape(7, 24).mean(axis=0)
        weekly_profile = profile - np.tile(daily_profile, 7)
        daily = daily_profile[slots % 24]
        weekly = weekly_profile[slots]
        residual = values - trend - daily - weekly
        if not np.allclose(values, trend + daily + weekly + residual):
            raise ValueError(f"Decomposition reconstruction failed: {meter}")
        if not np.allclose(weekly_profile.reshape(7, 24).mean(axis=0), 0):
            raise ValueError("Weekly deviations are not centered by hour")

        components["trend"][meter] = trend
        components["daily"][meter] = daily
        components["weekly"][meter] = weekly
        components["residual"][meter] = residual

        reductions = -np.diff(errors) / total
        if np.any(reductions < -1e-10):
            raise ValueError("Nested model error increased")
        statistics.append({
            "meter": meter,
            "site_id": metadata.loc[meter, "site_id"],
            "n_observed": int(observed.sum()),
            "trend_fraction": reductions[0],
            "daily_increment": reductions[1],
            "weekly_increment": reductions[2],
            "residual_fraction": errors[-1] / total,
            "r2": 1 - errors[-1] / total,
        })

    return components, pd.DataFrame(statistics).set_index("meter")


def seasonal_profiles(components: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, pd.DataFrame]:

    index = components["daily"].index
    if not isinstance(index, pd.DatetimeIndex):
        raise TypeError("Seasonal component index must be a DatetimeIndex")
    hours = index.hour.to_numpy(dtype=np.int64)
    slots = (24 * index.day_of_week + index.hour).to_numpy(dtype=np.int64)
    daily = components["daily"].groupby(hours).mean()
    weekly = components["weekly"].groupby(slots).mean()
    daily.index.name = "hour"
    weekly.index.name = "hour_of_week"

    return daily, weekly
