import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

from prepare_data import ROOT


def save_plot(name):
    plt.tight_layout()
    plt.savefig(ROOT / "_plot_result" / name, dpi=150, bbox_inches="tight")
    plt.close()


def percent_axis(ax):
    ## Show the y-axis from 0% to 100%.
    ax.set_ylim(0, 100)
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=100))


def plot_results(hourly, results, tuning, distributions, matrices):
    ## 1. Daily power and where validation and test start.
    plt.figure(figsize=(12, 4))
    daily = hourly["Global_active_power"].resample("D").mean()
    plt.plot(daily.index, daily, linewidth=0.7)
    for split, color in [("validation", "orange"), ("test", "red")]:
        start = hourly.index[hourly["split"] == split][0]
        plt.axvline(start, color=color, linestyle="--", label=f"{split} starts")
    plt.ylabel("Daily mean active power (kW)")
    plt.title("Household consumption and chronological splits")
    plt.legend()
    save_plot("power_timeline.png")

    ## 2. Validation macro F1 for every C and gamma.
    plt.figure(figsize=(11, 5))
    for name, group in tuning.groupby("experiment", sort=False):
        plt.plot(range(len(group)), group["validation_macro_f1"] * 100, marker="o", label=name)
    names = tuning["candidate"].unique()
    plt.xticks(range(len(names)), names, rotation=35, ha="right", fontsize=8)
    plt.xlabel("SVM parameter candidate")
    plt.ylabel("Validation macro F1 (%)")
    percent_axis(plt.gca())
    plt.title("SVM parameter selection within each labeling experiment")
    plt.legend()
    save_plot("parameter_comparison.png")

    ## 3. Test macro F1 of SVM and the baseline.
    x = np.arange(len(results))
    plt.figure(figsize=(10, 5))
    bars1 = plt.bar(x - 0.18, results["test_macro_f1"] * 100, 0.36, label="SVM")
    bars2 = plt.bar(x + 0.18, results["baseline_macro_f1"] * 100, 0.36, label="Most frequent baseline")
    plt.bar_label(bars1, fmt="%.1f%%", padding=3)
    plt.bar_label(bars2, fmt="%.1f%%", padding=3)
    plt.xticks(x, results["experiment"], rotation=12)
    plt.ylabel("Test macro F1 (%)")
    percent_axis(plt.gca())
    plt.title("Different label tasks: scores are descriptive, not a task ranking")
    plt.legend()
    save_plot("experiment_comparison.png")

    ## 4. Confusion matrices. Each actual-class row adds up to 100%.
    fig, axes = plt.subplots(2, 2, figsize=(11, 9))
    for ax, (name, (classes, matrix)) in zip(axes.flat, matrices.items()):
        percent = matrix * 100.0 / matrix.sum(axis=1, keepdims=True)
        image = ax.imshow(percent, cmap="Blues", vmin=0, vmax=100)
        bar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
        bar.set_label("Actual class (%)")
        bar.ax.yaxis.set_major_formatter(PercentFormatter(xmax=100))
        for row in range(len(classes)):
            for col in range(len(classes)):
                color = "white" if percent[row, col] > 50 else "black"
                ax.text(col, row, f"{percent[row, col]:.1f}%", ha="center", va="center", color=color)
        ax.set_xticks(range(len(classes)), classes, rotation=20)
        ax.set_yticks(range(len(classes)), classes)
        ax.set(xlabel="Predicted", ylabel="Actual", title=f"{name}\nRow-normalized (%)")
    save_plot("confusion_matrices.png")

    ## 5. Class proportions in each split.
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for ax, name in zip(axes.flat, results["experiment"]):
        counts = distributions.loc[distributions["experiment"] == name]
        table = counts.pivot(index="split", columns="class", values="count")
        table = table.reindex(index=["train", "validation", "test"], columns=matrices[name][0])
        (table.div(table.sum(axis=1), axis=0) * 100).plot.bar(stacked=True, ax=ax, rot=0)
        ax.set(title=name, ylabel="Class distribution (%)", xlabel="")
        percent_axis(ax)
        ax.legend(fontsize=7)
    save_plot("class_distribution.png")


def plot_learning_curves(curve, results, tuning):
    ## Learning curve: macro F1 when the SVM gets more training rows.
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    for ax, row in zip(axes.flat, results.itertuples()):
        part = curve.loc[curve["experiment"] == row.experiment]
        ax.plot(part["train_rows"], part["train_macro_f1"] * 100, marker="o", label="Training")
        ax.plot(part["train_rows"], part["validation_macro_f1"] * 100, marker="o", label="Validation")
        ax.set(title=f"{row.experiment} ({row.best_params})",
               xlabel="Training rows (hours)", ylabel="Macro F1 (%)")
        percent_axis(ax)
        ax.legend()
    fig.suptitle("SVM learning curves: training size vs macro F1")
    save_plot("learning_curves.png")

    ## Heatmap of validation macro F1 for every C and gamma.
    fig, axes = plt.subplots(2, 2, figsize=(11, 9))
    for ax, name in zip(axes.flat, results["experiment"]):
        part = tuning.loc[tuning["experiment"] == name]
        grid = part.pivot(index="C", columns="gamma", values="validation_macro_f1") * 100
        image = ax.imshow(grid.to_numpy(), cmap="Blues", vmin=0, vmax=100, origin="lower")
        for i in range(len(grid.index)):
            for j in range(len(grid.columns)):
                value = grid.iat[i, j]
                color = "white" if value > 50 else "black"
                ax.text(j, i, f"{value:.1f}%", ha="center", va="center", color=color)
        ax.set_xticks(range(len(grid.columns)), [f"{g:g}" for g in grid.columns])
        ax.set_yticks(range(len(grid.index)), [f"{c:g}" for c in grid.index])
        ax.set(xlabel="gamma", ylabel="C", title=f"{name}\nValidation macro F1 (%)")
        bar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
        bar.ax.yaxis.set_major_formatter(PercentFormatter(xmax=100))
    save_plot("c_gamma_heatmap.png")


def plot_flowchart():
    steps = ["Read semicolon-separated minute data", "Parse dates, missing values and duplicates",
             "Hourly means: keep at least 45 valid power minutes",
             "Chronological split: 60% train / 20% validation / 20% test",
             "Create 4 label schemes using training thresholds or fixed cuts",
             "For each C and gamma: train median imputer + scaler + RBF SVM",
             "Choose C and gamma by validation macro F1; draw training-size learning curve",
             "Evaluate selected SVM and baseline on test data",
             "Export CSV tables, predictions and plots"]
    fig, ax = plt.subplots(figsize=(10, 12))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    for i, step in enumerate(steps):
        y = 0.95 - i * 0.108
        ax.text(0.5, y, step, ha="center", va="center", fontsize=10,
                bbox=dict(boxstyle="round,pad=0.7", facecolor="#e4f1fb", edgecolor="#336699"))
        if i < len(steps) - 1:
            ax.annotate("", xy=(0.5, y - 0.078), xytext=(0.5, y - 0.03),
                        arrowprops=dict(arrowstyle="->", color="#336699"))
    save_plot("workflow.png")
