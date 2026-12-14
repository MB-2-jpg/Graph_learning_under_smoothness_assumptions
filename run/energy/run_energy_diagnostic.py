import sys
from pathlib import Path

project_root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(project_root))

from src.energy import data_preparation as dp
from src.energy import data_diagnostic as dd
from src.energy import plot_energy_data as plot


def run_diagnostic(data_directory: Path, output_directory: Path) -> None:

    consumption, metadata = dp.load_data(data_directory)
    dp.validate_data(consumption)

    statistics = dd.descriptive_statistics(consumption, metadata)
    meters = dd.select_representative_meters(statistics)

    output_directory.mkdir(parents=True, exist_ok=True)
    statistics.to_csv(output_directory / "descriptive_statistics.csv")
    statistics.loc[meters].to_csv(output_directory / "representative_meters.csv")

    plot.plot_consumption(consumption, meters, output_directory)
    plot.plot_descriptive_statistics(statistics, output_directory)

    print(f"Data shape: {consumption.shape}")
    print(statistics[["mean", "std", "cv"]].describe())
    print(f"Results saved in {output_directory}")


if __name__ == "__main__":

    data_directory = project_root / "data" / "energy" / "data_raw"
    output_directory = project_root / "outputs" / "energy" / "exploration"

    run_diagnostic(data_directory, output_directory)
