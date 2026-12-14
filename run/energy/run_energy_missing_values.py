import sys
from pathlib import Path

import pandas as pd

project_root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(project_root))

from src.energy import data_preparation as dp
from src.energy import missing_values as mv


def run_missing_values(data_directory: Path, output_directory: Path, source_path: Path) -> None:

    consumption, _ = dp.load_data(data_directory)
    dp.validate_data(consumption)

    original = mv.load_original_consumption(source_path, consumption)
    mask = mv.build_missing_mask(original, consumption)
    statistics = mv.summarize_missing_values(mask)

    slots = pd.read_csv(
        data_directory / "bdg2_2017_100_electricity.csv", usecols=["iso_slot"]
    )["iso_slot"]

    if not pd.DatetimeIndex(pd.to_datetime(slots, format="%G-W%V-%u-%H")).equals(mask.index):
        raise ValueError("Inconsistent ISO slots")

    output_directory.mkdir(parents=True, exist_ok=True)
    mask.index = pd.Index(slots, name="iso_slot")
    mask.to_csv(output_directory / "missing_mask.csv")
    statistics.to_csv(output_directory / "missing_values_summary.csv")

    numb_missing = int(mask.to_numpy().sum())
    print(f"Mask shape: {mask.shape}")
    print(f"Originally missing values: {numb_missing}/{mask.size}")
    print(f"Missing rate: {100 * numb_missing / mask.size:.3f}%")
    print(f"Affected meters: {int((statistics['numb_missing'] > 0).sum())}")
    print(f"Longest gap: {statistics['longest_gap_hours'].max()} hours")
    print(f"Results saved in {output_directory}")


if __name__ == "__main__":

    data_directory = project_root / "data" / "energy" / "data_raw"
    output_directory = project_root / "data" / "energy" / "data_interim"
    source_path = data_directory / "electricity_cleaned.csv"

    if not source_path.is_file():
        source_path = data_directory / "electricity_cleaned.txt"

    run_missing_values(data_directory, output_directory, source_path)
