from pathlib import Path

import numpy as np
import pandas as pd


def load_original_consumption(source_path: Path, consumption: pd.DataFrame) -> pd.DataFrame:

    original = pd.read_csv(
        source_path, usecols=["timestamp", *consumption.columns],
        parse_dates=["timestamp"], index_col="timestamp"
    )

    if original.index.has_duplicates:
        raise ValueError("Duplicated original timestamps")

    if not consumption.index.isin(original.index).all():
        raise ValueError("Missing original timestamps")

    original = original.loc[consumption.index, consumption.columns]
    original.index.name = consumption.index.name

    return original


def build_missing_mask(original: pd.DataFrame, consumption: pd.DataFrame) -> pd.DataFrame:

    if not original.index.equals(consumption.index) or not original.columns.equals(consumption.columns):
        raise ValueError("Inconsistent data alignment")

    mask = original.isna()
    reconstructed = original.interpolate(method="linear", limit_area="inside")

    if reconstructed.isna().any().any():
        raise ValueError("Unresolved missing values after reconstruction")

    rounded = np.array([
        float(format(value, ".4g")) for value in reconstructed.to_numpy().ravel()
    ]).reshape(consumption.shape)

    if not np.allclose(rounded, consumption.to_numpy(), rtol=1e-12, atol=1e-10):
        raise ValueError("Original data do not reproduce the project dataset")

    return mask.astype(np.uint8)


def summarize_missing_values(mask: pd.DataFrame) -> pd.DataFrame:

    statistics = pd.DataFrame(index=mask.columns)
    statistics.index.name = "meter"
    statistics["numb_missing"] = mask.sum(axis=0)
    statistics["missing_rate"] = statistics["numb_missing"] / len(mask)
    longest_gaps = []

    for meter in mask.columns:
        values = mask[meter].to_numpy(dtype=np.int8)
        transitions = np.diff(np.r_[0, values, 0])
        lengths = np.flatnonzero(transitions == -1) - np.flatnonzero(transitions == 1)
        longest_gaps.append(int(lengths.max()) if lengths.size else 0)

    statistics["longest_gap_hours"] = longest_gaps

    return statistics
