# tune_kmean.py
# Step 6: Fine-tune K-Means by changing its parameters
#
# Experiment 1 - Grid search
#   n_clusters : 2, 3, 4, 5, 6
#   init       : k-means++, random
#   n_init     : 1, 10, 20
#   max_iter   : 10, 100, 300
#   algorithm  : lloyd, elkan
#   scaler     : standard, minmax, robust   (how features are scaled before K-Means)
#
# Experiment 2 - Stability test
#   run the same setting with 10 different random seeds
#   to see how much init and n_init change the result
#
# The best setting is chosen by silhouette score (no label needed),
# because clustering is unsupervised. ARI / NMI / purity are only used to check.
#
# Input : results/eeg_features.csv
# Output: results/tuning_result.csv
#         results/tuning_best_per_k.csv
#         results/tuning_top10_ari.csv
#         results/tuning_stability.csv
#         results/cluster_result_tuned.csv
#         results/crosstab_tuned.csv

import os
import time
import pandas as pd
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, adjusted_rand_score, normalized_mutual_info_score
from evaluation import purity_score

OUT_DIR = "results"
RANDOM_STATE = 42

K_LIST = [2, 3, 4, 5, 6]
INIT_LIST = ["k-means++", "random"]
N_INIT_LIST = [1, 10, 20]
MAX_ITER_LIST = [10, 100, 300]
ALGORITHM_LIST = ["lloyd", "elkan"]
SCALER_LIST = ["standard", "minmax", "robust"]


def get_scaler(name):
    if name == "standard":
        return StandardScaler()
    if name == "minmax":
        return MinMaxScaler()
    return RobustScaler()


def run_one(X, label_5, label_2, k, init, n_init, max_iter, algorithm, seed):
    start = time.time()
    model = KMeans(n_clusters=k, init=init, n_init=n_init, max_iter=max_iter,
                   algorithm=algorithm, random_state=seed)
    cluster = model.fit_predict(X)
    used_time = time.time() - start

    return {
        "inertia": model.inertia_,
        "n_iter": model.n_iter_,
        "time_sec": used_time,
        "silhouette": silhouette_score(X, cluster),
        "ARI_5class": adjusted_rand_score(label_5, cluster),
        "NMI_5class": normalized_mutual_info_score(label_5, cluster),
        "purity_5class": purity_score(label_5, cluster),
        "ARI_seizure": adjusted_rand_score(label_2, cluster),
        "purity_seizure": purity_score(label_2, cluster),
    }, cluster


if __name__ == "__main__":
    df = pd.read_csv(os.path.join(OUT_DIR, "eeg_features.csv"))
    feature_cols = [c for c in df.columns if c not in ["file", "label", "mean"]]
    label_5 = df["label"]
    label_2 = df["label"].apply(lambda x: "seizure" if x == "E" else "non-seizure")

    # scale data once for each scaler
    X_scaled = {}
    for s in SCALER_LIST:
        X_scaled[s] = get_scaler(s).fit_transform(df[feature_cols])

    # ---------- Experiment 1: grid search ----------
    print("=== Experiment 1: Grid search ===")
    rows = []
    total = len(SCALER_LIST) * len(K_LIST) * len(INIT_LIST) * len(N_INIT_LIST) * len(MAX_ITER_LIST) * len(ALGORITHM_LIST)
    count = 0
    for scaler in SCALER_LIST:
        for k in K_LIST:
            for init in INIT_LIST:
                for n_init in N_INIT_LIST:
                    for max_iter in MAX_ITER_LIST:
                        for algorithm in ALGORITHM_LIST:
                            score, _ = run_one(X_scaled[scaler], label_5, label_2,
                                               k, init, n_init, max_iter, algorithm, RANDOM_STATE)
                            row = {"scaler": scaler, "k": k, "init": init, "n_init": n_init,
                                   "max_iter": max_iter, "algorithm": algorithm}
                            row.update(score)
                            rows.append(row)
                            count += 1
        print("scaler", scaler, "done (", count, "/", total, ")")

    tuning = pd.DataFrame(rows).round(4)
    tuning.to_csv(os.path.join(OUT_DIR, "tuning_result.csv"), index=False)

    # best setting for each k (highest silhouette)
    # silhouette depends on the scaler, so compare silhouette inside the same scaler only
    # here we keep it simple: best of each (scaler, k)
    # many settings give the same silhouette (same clusters), so if there is a tie
    # we prefer the safer setting: more n_init and more max_iter
    sorted_tuning = tuning.sort_values(["silhouette", "n_init", "max_iter"], ascending=False)
    best_per_k = sorted_tuning.drop_duplicates(["scaler", "k"])
    best_per_k = best_per_k.sort_values(["scaler", "k"]).reset_index(drop=True)
    best_per_k.to_csv(os.path.join(OUT_DIR, "tuning_best_per_k.csv"), index=False)

    print("\nBest setting for each scaler and k (by silhouette):")
    show_cols = ["scaler", "k", "init", "n_init", "max_iter", "algorithm",
                 "silhouette", "ARI_5class", "purity_5class", "ARI_seizure", "purity_seizure"]
    print(best_per_k[show_cols].to_string(index=False))

    # only for reference: which setting matches the true label best (k=5)
    # we do NOT use this to choose the model, because in real use there is no label
    top_ari = tuning[tuning["k"] == 5].sort_values("ARI_5class", ascending=False).head(10)
    top_ari.to_csv(os.path.join(OUT_DIR, "tuning_top10_ari.csv"), index=False)
    print("\nTop 5 settings by ARI (k=5, reference only):")
    print(top_ari[show_cols].head(5).to_string(index=False))

    # ---------- Experiment 2: stability with 10 seeds ----------
    print("\n=== Experiment 2: Stability (10 seeds, standard scaler, k=5) ===")
    rows = []
    for init in INIT_LIST:
        for n_init in N_INIT_LIST:
            for seed in range(10):
                score, _ = run_one(X_scaled["standard"], label_5, label_2,
                                   5, init, n_init, 300, "lloyd", seed)
                row = {"init": init, "n_init": n_init, "seed": seed}
                row.update(score)
                rows.append(row)
    stability = pd.DataFrame(rows).round(4)
    stability.to_csv(os.path.join(OUT_DIR, "tuning_stability.csv"), index=False)

    summary = stability.groupby(["init", "n_init"]).agg(
        inertia_mean=("inertia", "mean"), inertia_std=("inertia", "std"),
        silhouette_mean=("silhouette", "mean"), silhouette_std=("silhouette", "std"),
        ARI_mean=("ARI_5class", "mean"), ARI_std=("ARI_5class", "std"),
    ).round(4)
    print(summary)

    # ---------- Train the tuned model (k=5) ----------
    # choose the best k=5 setting with standard scaler, so it can be compared with k_mean.py
    tuned = best_per_k[(best_per_k["scaler"] == "standard") & (best_per_k["k"] == 5)].iloc[0]
    print("\nTuned model (standard, k=5): init =", tuned["init"], ", n_init =", tuned["n_init"],
          ", max_iter =", tuned["max_iter"], ", algorithm =", tuned["algorithm"])

    _, cluster = run_one(X_scaled["standard"], label_5, label_2, 5, tuned["init"],
                         int(tuned["n_init"]), int(tuned["max_iter"]), tuned["algorithm"], RANDOM_STATE)

    # keep pc1, pc2 from k_mean.py for plotting
    base = pd.read_csv(os.path.join(OUT_DIR, "cluster_result.csv"))
    result = base[["file", "label", "pc1", "pc2"]].copy()
    result["cluster_tuned"] = cluster
    result.to_csv(os.path.join(OUT_DIR, "cluster_result_tuned.csv"), index=False)

    ct = pd.crosstab(result["label"], result["cluster_tuned"])
    ct.to_csv(os.path.join(OUT_DIR, "crosstab_tuned.csv"))
    print(ct)

    print("\nSaved -> results/tuning_result.csv, tuning_best_per_k.csv, tuning_top10_ari.csv, tuning_stability.csv,")
    print("         cluster_result_tuned.csv, crosstab_tuned.csv")
