import sys
from pathlib import Path

project_root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(project_root))

from src.energy import data_preparation as dp
from src.energy import temporal_diagnostic as td
from src.energy import plot_temporal_diagnostic as plot


def run_periodicity(data_directory: Path, mask_path: Path, output_directory: Path) -> None:

    consumption, metadata = dp.load_data(data_directory)
    dp.validate_data(consumption)
    mask = td.load_missing_mask(mask_path, consumption)

    periods = (24, 168)
    acf = td.autocorrelation(consumption, max_lag=336)
    spectrum = td.periodogram(consumption)
    statistics = td.summarize_periodicity(consumption, mask, acf, spectrum, metadata, periods)

    output_directory.mkdir(parents=True, exist_ok=True)
    acf.to_csv(output_directory / "autocorrelation.csv")
    spectrum.to_csv(output_directory / "periodogram.csv")
    statistics.to_csv(output_directory / "periodicity_summary.csv")
    plot.plot_autocorrelation(acf, metadata, output_directory)
    plot.plot_periodogram(spectrum, metadata, output_directory)

    for period in periods:
        columns = [f"acf_{period}h", f"power_{period}h", f"abs_delta_{period}h"]
        print(f"Period: {period} hours")
        print(statistics[columns].describe().to_string())
    print(f"Results saved in {output_directory}")


if __name__ == "__main__":

    data_directory = project_root / "data" / "energy" / "data_raw"
    mask_path = project_root / "data" / "energy" / "data_interim" / "missing_mask.csv"
    output_directory = project_root / "outputs" / "energy" / "periodicity"

    run_periodicity(data_directory, mask_path, output_directory)
