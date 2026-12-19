from prepare_data import ROOT, prepare_data
from train_svm import run_experiments
from plot_results import plot_flowchart, plot_learning_curves, plot_results


def main():
    ## Run from any working directory; paths are based on this project.
    for folder in ["_result", "_evaluation", "_plot_result"]:
        (ROOT / folder).mkdir(exist_ok=True)
    hourly = prepare_data()
    results, tuning, distributions, matrices, curve = run_experiments(hourly)
    plot_results(hourly, results, tuning, distributions, matrices)
    plot_learning_curves(curve, results, tuning)
    plot_flowchart()
    print("Finished. See _evaluation, _result and _plot_result.")


if __name__ == "__main__":
    main()
