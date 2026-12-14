from pathlib import Path

import numpy as np
import pandas as pd


def load_data(data_directory: Path) -> tuple[pd.DataFrame, pd.DataFrame]:

    consumption = pd.read_csv(
        data_directory / "bdg2_2017_100_electricity.csv", index_col="iso_slot"
    )
    metadata = pd.read_csv(
        data_directory / "bdg2_2017_100_metadata.csv", index_col="meter"
    )

    consumption.index = pd.to_datetime(
        consumption.index, format="%G-W%V-%u-%H", errors="raise"
    )
    consumption.index.name = "local_time_slot"

    if metadata.index.has_duplicates or consumption.columns.has_duplicates:
        raise ValueError("Duplicated meter identifiers")

    if set(consumption.columns) != set(metadata.index):
        raise ValueError("Inconsistent meter identifiers")

    return consumption.astype(np.float64), metadata.loc[consumption.columns]


def validate_data(consumption: pd.DataFrame) -> None:

    expected_index = pd.date_range(
        consumption.index.min(), consumption.index.max(), freq="h"
    )

    if not consumption.index.equals(expected_index):
        raise ValueError("Irregular local time slots")

    if not np.isfinite(consumption.to_numpy()).all():
        raise ValueError("Non-finite measurements")

    if (consumption <= 0).any().any():
        raise ValueError("Non-positive consumption")

    if (consumption.nunique() <= 1).any():
        raise ValueError("Constant series")
