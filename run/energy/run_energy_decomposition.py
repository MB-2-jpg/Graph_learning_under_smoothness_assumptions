import sys
from pathlib import Path

project_root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(project_root))

from src.energy import data_preparation as dp
from src.energy import data_diagnostic as dd
from src.energy import temporal_diagnostic as td
from src.energy import seasonal_diagnostic as sd
from src.energy import plot_seasonal_diagnostic as plot


def run_decomposition(data_directory: Path, mask_path: Path, output_directory: Path) -> None:

    consumption, metadata = dp.load_data(data_directory)
    dp.validate_data(consumption)
    mask = td.load_missing_mask(mask_path, consumption)
    components, statistics = sd.decompose_series(consumption, mask, metadata)
    daily, weekly = sd.seasonal_profiles(components)
    meters = dd.select_representative_meters(dd.descriptive_statistics(consumption, metadata))

    output_directory.mkdir(parents=True, exist_ok=True)
    statistics.to_csv(output_directory / "decomposition_summary.csv")
    daily.to_csv(output_directory / "daily_profiles.csv")
    weekly.to_csv(output_directory / "weekly_profiles.csv")
    components["residual"].to_csv(output_directory / "residuals.csv")
    plot.plot_decomposition(consumption, components, daily, weekly, meters, output_directory)
    plot.plot_explained_variance(statistics, output_directory)

    columns = ["trend_fraction", "daily_increment", "weekly_increment", "residual_fraction", "r2"]
    print(statistics[columns].describe().to_string())
    print(f"Results saved in {output_directory}")


if __name__ == "__main__":

    data_directory = project_root / "data" / "energy" / "data_raw"
    mask_path = project_root / "data" / "energy" / "data_interim" / "missing_mask.csv"
    output_directory = project_root / "outputs" / "energy" / "decomposition"

    run_decomposition(data_directory, mask_path, output_directory)
