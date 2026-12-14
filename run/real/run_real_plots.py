import sys
from pathlib import Path


project_root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(project_root))

from src.real import results_preparation as rp
from src.real import plot_real_results as pr


if __name__ == "__main__":

    experiment_name = "experiment_fast_1"

    experiment_directory = project_root / "experiments" / "real" / experiment_name
    output_directory = project_root / "outputs" / "real" / experiment_name
    output_directory.mkdir(parents=True, exist_ok=True)

    results = rp.load_results(experiment_directory)

    available_results = rp.aggregate_results(results, paired=False)
    paired_results = rp.aggregate_results(results, paired=True)

    available_results.to_csv(output_directory / "available_results.csv", index=False)
    paired_results.to_csv(output_directory / "paired_results.csv", index=False)

    for paired, aggregated_results in ((False, available_results), (True, paired_results)):

        pr.plot_dataset_results(aggregated_results, "USPS", 10, paired, output_directory)
        pr.plot_mnist_results(aggregated_results, paired, output_directory)
        pr.plot_dataset_results(aggregated_results, "COIL20", 20, paired, output_directory)

    pr.plot_density_coverage(available_results, paired_results, output_directory)
    pr.plot_coil_class_sizes(project_root, experiment_directory, output_directory)

    print(f"Figures saved in {output_directory}")
