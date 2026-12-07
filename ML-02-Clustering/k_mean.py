# k_mean.py
# Step 3: K-Means clustering
#   3.1 Standardize features (mean = 0, std = 1)
#   3.2 Elbow method + silhouette for k = 2..10 to choose k
#   3.3 Train K-Means with k = 5 (5 sets A-E) and k = 2 (normal vs seizure)
#   3.4 Reduce to 2D with PCA (only for plotting)
# Input : results/eeg_features.csv
# Output: results/elbow_result.csv
#         results/cluster_result.csv
#         results/cluster_centers.csv

import os
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

OUT_DIR = "results"
K_MAIN = 5
RANDOM_STATE = 42


def load_features():
    df = pd.read_csv(os.path.join(OUT_DIR, "eeg_features.csv"))
    feature_cols = [c for c in df.columns if c not in ["file", "label"]]
    # mean of the signal is not useful for brain state, drop it
    feature_cols.remove("mean")
    return df, feature_cols


def run_elbow(X, k_min=2, k_max=10):
    result = []
    for k in range(k_min, k_max + 1):
        model = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE)
        labels = model.fit_predict(X)
        sil = silhouette_score(X, labels)
        result.append([k, model.inertia_, sil])
        print("k =", k, " inertia =", round(model.inertia_, 2), " silhouette =", round(sil, 4))
    return pd.DataFrame(result, columns=["k", "inertia", "silhouette"])


if __name__ == "__main__":
    df, feature_cols = load_features()
    print("Use", len(feature_cols), "features:", feature_cols)

    # standardize
    scaler = StandardScaler()
    X = scaler.fit_transform(df[feature_cols])

    # elbow method
    print("\n--- Elbow method ---")
    elbow = run_elbow(X)
    elbow.to_csv(os.path.join(OUT_DIR, "elbow_result.csv"), index=False)

    # K-Means with k = 5
    print("\n--- Train K-Means k =", K_MAIN, "---")
    km5 = KMeans(n_clusters=K_MAIN, n_init=10, random_state=RANDOM_STATE)
    cluster_k5 = km5.fit_predict(X)

    # K-Means with k = 2
    print("--- Train K-Means k = 2 ---")
    km2 = KMeans(n_clusters=2, n_init=10, random_state=RANDOM_STATE)
    cluster_k2 = km2.fit_predict(X)

    # PCA 2D for plotting
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X)
    print("PCA explained variance:", pca.explained_variance_ratio_.round(3))

    # save cluster result
    result = df[["file", "label"]].copy()
    result["cluster_k5"] = cluster_k5
    result["cluster_k2"] = cluster_k2
    result["pc1"] = X_pca[:, 0]
    result["pc2"] = X_pca[:, 1]
    result.to_csv(os.path.join(OUT_DIR, "cluster_result.csv"), index=False)

    # save cluster centers (back to original scale)
    centers = scaler.inverse_transform(km5.cluster_centers_)
    centers = pd.DataFrame(centers, columns=feature_cols)
    centers.insert(0, "cluster", range(K_MAIN))
    centers.to_csv(os.path.join(OUT_DIR, "cluster_centers.csv"), index=False)

    print("\nCluster size (k=5):")
    print(result["cluster_k5"].value_counts().sort_index())
    print("Saved -> results/elbow_result.csv, results/cluster_result.csv, results/cluster_centers.csv")
