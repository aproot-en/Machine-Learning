# plot_result.py
# Step 5: Read every .csv result and plot the figures
# Input : results/*.csv
# Output: figures/*.png

import os
import pandas as pd
import matplotlib.pyplot as plt

OUT_DIR = "results"
FIG_DIR = "figures"
FS = 173.61

SET_NAME = {
    "A": "A: Healthy eyes open",
    "B": "B: Healthy eyes closed",
    "C": "C: Interictal (epileptogenic zone)",
    "D": "D: Interictal (opposite hemisphere)",
    "E": "E: Ictal (seizure)",
}
COLORS = ["tab:blue", "tab:orange", "tab:green", "tab:red", "tab:purple"]


def plot_raw_signal():
    # one example signal from each set
    raw = pd.read_csv(os.path.join(OUT_DIR, "eeg_raw.csv"))
    signal_cols = [c for c in raw.columns if c.startswith("x")]
    time = [i / FS for i in range(len(signal_cols))]

    fig, axes = plt.subplots(5, 1, figsize=(12, 10), sharex=True)
    for i, lab in enumerate(["A", "B", "C", "D", "E"]):
        row = raw[raw["label"] == lab].iloc[0]
        axes[i].plot(time, row[signal_cols].values, color=COLORS[i], linewidth=0.6)
        axes[i].set_title(SET_NAME[lab] + "  (" + row["file"] + ")", fontsize=10)
        axes[i].set_ylabel("uV")
    axes[-1].set_xlabel("Time (s)")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "1_raw_signal.png"), dpi=150)
    plt.close()


def plot_feature_boxplot():
    feat = pd.read_csv(os.path.join(OUT_DIR, "eeg_features.csv"))
    show = ["std", "line_length", "zero_cross", "log_delta", "log_alpha", "log_beta"]
    labels = ["A", "B", "C", "D", "E"]

    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    axes = axes.flatten()
    for i, col in enumerate(show):
        data = [feat[feat["label"] == lab][col] for lab in labels]
        axes[i].boxplot(data, tick_labels=labels)
        axes[i].set_title(col)
        axes[i].set_xlabel("Set")
    plt.suptitle("Feature distribution by EEG set")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "2_feature_boxplot.png"), dpi=150)
    plt.close()


def plot_elbow():
    elbow = pd.read_csv(os.path.join(OUT_DIR, "elbow_result.csv"))

    fig, ax1 = plt.subplots(figsize=(8, 5))
    ax1.plot(elbow["k"], elbow["inertia"], "o-", color="tab:blue", label="Inertia (WCSS)")
    ax1.set_xlabel("Number of clusters (k)")
    ax1.set_ylabel("Inertia (WCSS)", color="tab:blue")

    ax2 = ax1.twinx()
    ax2.plot(elbow["k"], elbow["silhouette"], "s--", color="tab:red", label="Silhouette")
    ax2.set_ylabel("Silhouette score", color="tab:red")

    plt.title("Elbow method and Silhouette score")
    fig.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "3_elbow.png"), dpi=150)
    plt.close()


def plot_cluster_pca():
    res = pd.read_csv(os.path.join(OUT_DIR, "cluster_result.csv"))

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    # left: true label
    for i, lab in enumerate(["A", "B", "C", "D", "E"]):
        sub = res[res["label"] == lab]
        axes[0].scatter(sub["pc1"], sub["pc2"], s=15, color=COLORS[i], label=SET_NAME[lab])
    axes[0].set_title("True label (Set A-E)")
    axes[0].set_xlabel("PC1")
    axes[0].set_ylabel("PC2")
    axes[0].legend(fontsize=8)

    # right: K-Means cluster
    for c in sorted(res["cluster_k5"].unique()):
        sub = res[res["cluster_k5"] == c]
        axes[1].scatter(sub["pc1"], sub["pc2"], s=15, color=COLORS[c], label="Cluster " + str(c))
    axes[1].set_title("K-Means result (k=5)")
    axes[1].set_xlabel("PC1")
    axes[1].set_ylabel("PC2")
    axes[1].legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "4_cluster_pca_k5.png"), dpi=150)
    plt.close()

    # k = 2
    fig, ax = plt.subplots(figsize=(8, 6))
    for c in sorted(res["cluster_k2"].unique()):
        sub = res[res["cluster_k2"] == c]
        ax.scatter(sub["pc1"], sub["pc2"], s=15, color=COLORS[c], label="Cluster " + str(c))
    seizure = res[res["label"] == "E"]
    ax.scatter(seizure["pc1"], seizure["pc2"], s=40, facecolors="none",
               edgecolors="black", linewidths=0.6, label="True seizure (Set E)")
    ax.set_title("K-Means result (k=2)")
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "5_cluster_pca_k2.png"), dpi=150)
    plt.close()


def plot_crosstab(file_name, title, out_name):
    ct = pd.read_csv(os.path.join(OUT_DIR, file_name), index_col=0)

    fig, ax = plt.subplots(figsize=(7, 5))
    im = ax.imshow(ct.values, cmap="Blues")
    ax.set_xticks(range(len(ct.columns)))
    ax.set_xticklabels(["Cluster " + str(c) for c in ct.columns])
    ax.set_yticks(range(len(ct.index)))
    ax.set_yticklabels(ct.index)
    for i in range(ct.shape[0]):
        for j in range(ct.shape[1]):
            v = ct.values[i, j]
            color = "white" if v > ct.values.max() / 2 else "black"
            ax.text(j, i, str(v), ha="center", va="center", color=color)
    ax.set_xlabel("K-Means cluster")
    ax.set_ylabel("True label")
    ax.set_title(title)
    plt.colorbar(im)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, out_name), dpi=150)
    plt.close()


def plot_evaluation():
    ev = pd.read_csv(os.path.join(OUT_DIR, "evaluation.csv"))
    metrics = ["silhouette", "ARI", "NMI", "purity"]

    fig, ax = plt.subplots(figsize=(8, 5))
    width = 0.35
    x = range(len(metrics))
    for i in range(len(ev)):
        values = ev.loc[i, metrics].values.astype(float)
        pos = [p + i * width for p in x]
        bars = ax.bar(pos, values, width, label=ev.loc[i, "model"])
        for b, v in zip(bars, values):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.01, str(round(v, 2)), ha="center", fontsize=8)
    ax.set_xticks([p + width / 2 for p in x])
    ax.set_xticklabels(metrics)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Clustering evaluation")
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "8_evaluation.png"), dpi=150)
    plt.close()


def plot_tuning_scaler_k():
    # best setting of each (scaler, k): silhouette and ARI
    best = pd.read_csv(os.path.join(OUT_DIR, "tuning_best_per_k.csv"))
    metrics = ["silhouette", "ARI_5class", "purity_seizure"]
    titles = ["Silhouette (no label)", "ARI vs Set A-E", "Purity seizure vs non-seizure"]

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    for i, m in enumerate(metrics):
        for j, scaler in enumerate(["standard", "minmax", "robust"]):
            sub = best[best["scaler"] == scaler]
            axes[i].plot(sub["k"], sub[m], "o-", color=COLORS[j], label=scaler)
        axes[i].set_title(titles[i])
        axes[i].set_xlabel("k")
        axes[i].set_xticks(sorted(best["k"].unique()))
        axes[i].legend()
    plt.suptitle("Tuning: effect of scaler and k (best setting of each)")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "9_tuning_scaler_k.png"), dpi=150)
    plt.close()


def plot_tuning_params():
    # effect of init, n_init, max_iter, algorithm (standard scaler, k=5)
    t = pd.read_csv(os.path.join(OUT_DIR, "tuning_result.csv"))
    t = t[(t["scaler"] == "standard") & (t["k"] == 5)]
    params = ["init", "n_init", "max_iter", "algorithm"]

    fig, axes = plt.subplots(2, 4, figsize=(16, 7))
    for i, p in enumerate(params):
        mean_score = t.groupby(p)[["inertia", "silhouette"]].mean()
        names = [str(v) for v in mean_score.index]

        axes[0, i].bar(names, mean_score["inertia"], color="tab:blue")
        axes[0, i].set_ylim(mean_score["inertia"].min() * 0.97, mean_score["inertia"].max() * 1.01)
        axes[0, i].set_title(p + " -> inertia (lower better)")

        axes[1, i].bar(names, mean_score["silhouette"], color="tab:red")
        axes[1, i].set_ylim(mean_score["silhouette"].min() * 0.97, mean_score["silhouette"].max() * 1.01)
        axes[1, i].set_title(p + " -> silhouette (higher better)")
    plt.suptitle("Tuning: average effect of each parameter (standard scaler, k=5)")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "10_tuning_params.png"), dpi=150)
    plt.close()


def plot_tuning_stability():
    st = pd.read_csv(os.path.join(OUT_DIR, "tuning_stability.csv"))
    groups = []
    names = []
    for init in ["k-means++", "random"]:
        for n_init in [1, 10, 20]:
            sub = st[(st["init"] == init) & (st["n_init"] == n_init)]
            groups.append(sub)
            names.append(init + "\nn_init=" + str(n_init))

    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    axes[0].boxplot([g["inertia"] for g in groups], tick_labels=names)
    axes[0].set_title("Inertia over 10 random seeds (lower better)")
    axes[1].boxplot([g["ARI_5class"] for g in groups], tick_labels=names)
    axes[1].set_title("ARI vs Set A-E over 10 random seeds")
    plt.suptitle("Tuning: stability of init and n_init (standard scaler, k=5)")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "11_tuning_stability.png"), dpi=150)
    plt.close()


if __name__ == "__main__":
    os.makedirs(FIG_DIR, exist_ok=True)

    plot_raw_signal()
    plot_feature_boxplot()
    plot_elbow()
    plot_cluster_pca()
    plot_crosstab("crosstab_k5.csv", "True label vs Cluster (k=5)", "6_crosstab_k5.png")
    plot_crosstab("crosstab_k2.csv", "Seizure vs Cluster (k=2)", "7_crosstab_k2.png")
    plot_evaluation()

    # figures from tune_kmean.py (only if it was run)
    if os.path.exists(os.path.join(OUT_DIR, "tuning_result.csv")):
        plot_tuning_scaler_k()
        plot_tuning_params()
        plot_tuning_stability()
        plot_crosstab("crosstab_tuned.csv", "True label vs Cluster (tuned k=5)", "12_crosstab_tuned.png")

    print("Saved all figures in folder:", FIG_DIR)
