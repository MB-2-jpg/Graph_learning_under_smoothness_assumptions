import pandas as pd


def descriptive_statistics(consumption: pd.DataFrame, metadata: pd.DataFrame) -> pd.DataFrame:

    statistics = consumption.describe().T
    statistics["cv"] = statistics["std"] / statistics["mean"]
    statistics.index.name = "meter"

    return metadata.join(statistics)


def select_representative_meters(statistics: pd.DataFrame) -> list[str]:

    meters = []

    for _, site in statistics.groupby("site_id", sort=True):
        median = site["mean"].median()
        meter = (site["mean"] - median).abs().idxmin()
        meters.append(meter)

    return meters
