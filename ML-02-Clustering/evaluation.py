# evaluation.py
# Step 4: Evaluate clustering result
#   Internal metrics (no label needed):
#       - Silhouette score       (higher is better, -1 to 1)
#       - Davies-Bouldin index   (lower is better)
#       - Calinski-Harabasz      (higher is better)
#   External metrics (compare with true label A-E):
#       - Adjusted Rand Index (ARI)
#       - Normalized Mutual Information (NMI)
#       - Purity
# Input : results/eeg_features.csv, results/cluster_result.csv
# Output: results/evaluation.csv
#         results/crosstab_k5.csv
#         results/crosstab_k2.csv

import os
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (silhouette_score, davies_bouldin_score,
                             calinski_harabasz_score, adjusted_rand_score,
                             normalized_mutual_info_score)

OUT_DIR = "results"


def purity_score(true_label, cluster):
    # for each cluster take the most common true label, then count correct
    table = pd.crosstab(cluster, true_label)
    return table.max(axis=1).sum() / table.values.sum()


def evaluate(X, true_label, cluster, name):
    return {
        "model": name,
        "n_clusters": len(set(cluster)),
        "silhouette": silhouette_score(X, cluster),
        "davies_bouldin": davies_bouldin_score(X, cluster),
        "calinski_harabasz": calinski_harabasz_score(X, cluster),
        "ARI": adjusted_rand_score(true_label, cluster),
        "NMI": normalized_mutual_info_score(true_label, cluster),
        "purity": purity_score(true_label, cluster),
    }


if __name__ == "__main__":
    features = pd.read_csv(os.path.join(OUT_DIR, "eeg_features.csv"))
    result = pd.read_csv(os.path.join(OUT_DIR, "cluster_result.csv"))

    # use the same features as k_mean.py
    feature_cols = [c for c in features.columns if c not in ["file", "label", "mean"]]
    X = StandardScaler().fit_transform(features[feature_cols])

    # label for 5 classes (A-E)
    label_5 = result["label"]
    # label for 2 classes: E = seizure, others = non-seizure
    label_2 = result["label"].apply(lambda x: "seizure" if x == "E" else "non-seizure")

    scores = []
    scores.append(evaluate(X, label_5, result["cluster_k5"], "KMeans k=5 vs A-E"))
    scores.append(evaluate(X, label_2, result["cluster_k2"], "KMeans k=2 vs seizure/non-seizure"))
    scores = pd.DataFrame(scores).round(4)
    scores.to_csv(os.path.join(OUT_DIR, "evaluation.csv"), index=False)

    print("=== Evaluation ===")
    print(scores.to_string(index=False))

    # crosstab: true label vs cluster
    ct5 = pd.crosstab(result["label"], result["cluster_k5"])
    ct2 = pd.crosstab(label_2, result["cluster_k2"])
    ct5.to_csv(os.path.join(OUT_DIR, "crosstab_k5.csv"))
    ct2.to_csv(os.path.join(OUT_DIR, "crosstab_k2.csv"))

    print("\n=== True label vs Cluster (k=5) ===")
    print(ct5)
    print("\n=== Seizure vs Cluster (k=2) ===")
    print(ct2)
    print("\nSaved -> results/evaluation.csv, results/crosstab_k5.csv, results/crosstab_k2.csv")
