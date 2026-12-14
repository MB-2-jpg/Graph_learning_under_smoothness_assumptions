import numpy as np
import pandas as pd


def correlation_matrix(series: pd.DataFrame, mask: pd.DataFrame) -> pd.DataFrame:

    return series.mask(mask).corr()


def pair_statistics(series: pd.DataFrame, mask: pd.DataFrame,
                    metadata: pd.DataFrame, series_type: str) -> pd.DataFrame:

    correlation = correlation_matrix(series, mask).to_numpy()
    complete_correlation = series.corr().to_numpy()
    observed = (~mask).to_numpy(dtype=np.int64)
    counts = observed.T @ observed
    i, j = np.triu_indices(len(series.columns), k=1)
    sites = metadata.loc[series.columns, "site_id"].to_numpy()
    usage = metadata.loc[series.columns, "primaryspaceusage"].to_numpy()
    meters = series.columns.to_numpy()

    return pd.DataFrame({"series_type": series_type, "meter_i": meters[i], "meter_j": meters[j],
                         "site_i": sites[i], "site_j": sites[j], "same_site": sites[i] == sites[j],
                         "same_usage": usage[i] == usage[j], "n_observed_pairs": counts[i, j],
                         "correlation": correlation[i, j], "correlation_all": complete_correlation[i, j],
                         "abs_delta": np.abs(correlation[i, j] - complete_correlation[i, j])})


def pca_variance(series: pd.DataFrame, mask: pd.DataFrame, series_type: str) -> pd.DataFrame:

    values = series.loc[~mask.any(axis=1)].to_numpy(dtype=float)
    if len(values) <= values.shape[1] or np.any(values.std(axis=0) == 0):
        raise ValueError("Insufficient complete observations or constant channel for PCA")
    standardized = (values - values.mean(axis=0)) / values.std(axis=0)
    eigenvalues = np.linalg.eigvalsh(standardized.T @ standardized / len(values))[::-1]
    eigenvalues = np.maximum(eigenvalues, 0)
    fractions = eigenvalues / eigenvalues.sum()

    return pd.DataFrame({"series_type": series_type, "component": np.arange(1, len(fractions)+1),
                         "eigenvalue": eigenvalues, "variance_fraction": fractions,
                         "cumulative_fraction": np.cumsum(fractions), "n_complete_rows": len(values)})


def select_meter_pairs(consumption: pd.DataFrame, metadata: pd.DataFrame) -> list[tuple[str, str, str]]:

    pairs = []
    for site, group in metadata.groupby("site_id", sort=True):
        means = consumption[group.index].mean()
        selected = (means - means.median()).abs().sort_values(kind="stable").index[:2]
        if len(selected) != 2:
            raise ValueError("At least two meters per site are required")
        pairs.append((site, selected[0], selected[1]))
    return pairs


def cross_correlation(series: pd.DataFrame, mask: pd.DataFrame, pairs: list[tuple[str, str, str]],
                      series_type: str, max_lag: int) -> pd.DataFrame:

    results = []
    for site, first, second in pairs:
        x, y = series[first].to_numpy(), series[second].to_numpy()
        mx, my = mask[first].to_numpy(), mask[second].to_numpy()
        for lag in range(-max_lag, max_lag+1):
            start, end = max(0, -lag), min(len(x), len(x)-lag)
            valid = ~(mx[start:end] | my[start+lag:end+lag])
            left, right = x[start:end][valid], y[start+lag:end+lag][valid]
            value = np.nan
            if len(left) > 1 and left.std() > 0 and right.std() > 0:
                value = np.corrcoef(left, right)[0, 1]
            results.append({"series_type": series_type, "site_id": site, "meter_i": first,
                            "meter_j": second, "lag_hours": lag, "correlation": value,
                            "n_observed_pairs": len(left)})
    return pd.DataFrame(results)


def correlation_stability(series: pd.DataFrame, mask: pd.DataFrame, metadata: pd.DataFrame,
                          series_type: str, block_hours: int) -> pd.DataFrame:

    if len(series) % block_hours:
        raise ValueError("Incomplete block")
    matrices = []
    for start in range(0, len(series), block_hours):
        end = start + block_hours
        matrices.append(correlation_matrix(series.iloc[start:end], mask.iloc[start:end]).to_numpy())
    i, j = np.triu_indices(len(series.columns), k=1)
    sites = metadata.loc[series.columns, "site_id"].to_numpy()
    same_site = sites[i] == sites[j]
    results = []
    for a, first in enumerate(matrices):
        for b, second in enumerate(matrices):
            delta = first[i, j] - second[i, j]
            for group, selected in (("all", np.ones(len(i), dtype=bool)),
                                    ("within_site", same_site), ("between_sites", ~same_site)):
                values = delta[selected]
                valid = np.isfinite(values)
                rms = np.sqrt(np.mean(values[valid]**2)) if valid.any() else np.nan
                results.append({"series_type": series_type, "block_i": a+1, "block_j": b+1,
                                "group": group, "rms_difference": rms, "n_pairs": valid.sum()})
    return pd.DataFrame(results)
