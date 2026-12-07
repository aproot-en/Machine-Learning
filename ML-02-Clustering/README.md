
# ML-02-Clustering

EEG clustering is a Python project that groups electroencephalography (EEG) signals by brain state using **K-Means**. It loads raw EEG segments, filters them, extracts time and frequency features, clusters them without labels, evaluates the clusters against the true labels, fine-tunes the K-Means parameters, and saves every result as `.csv` before plotting it.

### Dataset and Experiment Setup

| Setting | Recorded value |
| --- | --- |
| Dataset | [Bonn EEG Dataset (Kaggle)](https://www.kaggle.com/datasets/quands/eeg-dataset) |
| Segments | 500 single-channel EEG segments, 100 per set |
| Segment length | 23.6 s, 4,097 points, sampled at 173.61 Hz |
| Sets (folder) | A (Z) healthy, eyes open · B (O) healthy, eyes closed · C (N) interictal, epileptogenic zone · D (F) interictal, opposite hemisphere · E (S) ictal (seizure) |
| Preprocessing | Butterworth low-pass filter 40 Hz (order 4, `filtfilt`) |
| Features | 18 features: std, min, max, range, skewness, kurtosis, line length, zero crossing + log and relative band power (delta, theta, alpha, beta, gamma, Welch PSD) |
| Scaling | StandardScaler (mean 0, std 1) |
| Algorithm | K-Means, `k-means++`, `n_init=10`, `random_state=42` |
| Models | k = 5 (Set A–E) and k = 2 (seizure vs non-seizure) |
| Choosing k | Elbow method (inertia) + silhouette score, k = 2–10 |
| Visualization | PCA to 2D (PC1 + PC2 explain 70.0% of the variance) |

### Workflow

```mermaid
flowchart TD
    A[EEG-Dataset<br/>500 txt files, 5 sets] --> B[load_data.py<br/>read all files]
    B --> B1[(results/eeg_raw.csv)]
    B1 --> C[preprocess.py<br/>low-pass filter 40 Hz<br/>+ feature extraction]
    C --> C1[(results/eeg_features.csv)]
    C1 --> D[k_mean.py<br/>StandardScaler, elbow,<br/>K-Means k=5 and k=2, PCA]
    D --> D1[(results/cluster_result.csv<br/>elbow_result.csv)]
    D1 --> E[evaluation.py<br/>Silhouette, DBI, CH,<br/>ARI, NMI, Purity]
    E --> E1[(results/evaluation.csv<br/>crosstab_k5.csv, crosstab_k2.csv)]
    C1 --> F[tune_kmean.py<br/>540-setting grid search<br/>+ 10-seed stability test]
    F --> F1[(results/tuning_*.csv)]
    E1 --> G[plot_result.py<br/>read csv and plot]
    F1 --> G
    G --> H[figures/*.png]
```

K-Means picks `k` centers, assigns each segment to the nearest center, moves each center to the mean of its segments, and repeats until the centers stop moving. It minimizes inertia, the sum of squared distances to the centers. Labels are not used in training, only in evaluation.

## Project Structure

```text
clustering/
├── k_cluster_run.py      # Runs the whole project (all steps in order)
├── load_data.py          # Step 1: txt files -> results/eeg_raw.csv
├── preprocess.py         # Step 2: filter + features -> results/eeg_features.csv
├── k_mean.py             # Step 3: elbow + K-Means + PCA -> results/cluster_result.csv
├── evaluation.py         # Step 4: metrics -> results/evaluation.csv, crosstab
├── tune_kmean.py         # Step 5: fine-tune K-Means parameters -> results/tuning_*.csv
├── plot_result.py        # Step 6: read csv -> figures/*.png
├── requirements.txt      # Python packages
├── Overview_data.txt     # Dataset description
├── EEG-Dataset/          # Raw data: Z, O, N, F, S folders
├── results/              # All output .csv files
└── figures/              # All output .png figures
```

### Clustering Performance

| Model | Compared with | Silhouette | Davies-Bouldin | ARI | NMI | Purity |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| K-Means, k = 5 | Set A–E | 0.358 | 1.033 | 0.425 | 0.559 | 0.586 |
| K-Means, k = 2 | Seizure vs non-seizure | **0.510** | **0.931** | **0.744** | **0.618** | **0.944** |

| True label (k = 5) | Cluster 0 | Cluster 1 | Cluster 2 | Cluster 3 | Cluster 4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| A – healthy, eyes open | **84** | 0 | 16 | 0 | 0 |
| B – healthy, eyes closed | **99** | 0 | 1 | 0 | 0 |
| C – interictal | 7 | 0 | **92** | 0 | 1 |
| D – interictal | 4 | 0 | **85** | 8 | 3 |
| E – seizure | 1 | **34** | 3 | 2 | **60** |

<table>
  <tr>
    <td align="center" width="33%"><img src="figures/3_elbow.png" alt="Elbow method and silhouette score"></td>
    <td align="center" width="33%"><img src="figures/4_cluster_pca_k5.png" alt="PCA plot of true labels and K-Means clusters"></td>
    <td align="center" width="33%"><img src="figures/6_crosstab_k5.png" alt="True label vs cluster for k = 5"></td>
  </tr>
  <tr>
    <td align="center"><b>Elbow and silhouette</b><br/>Silhouette is highest at k = 2 (0.51), so the data has two natural groups: seizure and non-seizure.</td>
    <td align="center"><b>PCA: true label vs K-Means (k = 5)</b><br/>The healthy, interictal and seizure groups separate clearly. A/B and C/D overlap.</td>
    <td align="center"><b>True label vs cluster (k = 5)</b><br/>Cluster 0 = healthy, cluster 2 = interictal, clusters 1 + 4 = seizure.</td>
  </tr>
</table>

---

### Fine-Tuning K-Means Parameters

| Parameter | Values tested | Effect on result |
| --- | --- | --- |
| `scaler` | standard, minmax, robust | **Largest effect.** `robust` gives the highest silhouette (0.657 at k = 3) but puts A, B and C in one cluster (ARI 0.08). `standard` matches the labels best. |
| `n_clusters` | 2, 3, 4, 5, 6 | k = 2 is best for seizure detection (ARI 0.73–0.75). k = 4–5 is best for the five sets. |
| `n_init` | 1, 10, 20 | **Important.** Inertia std over 10 seeds: ~100–117 (n_init = 1) → 0–0.6 (n_init = 20). |
| `init` | k-means++, random | `k-means++` converges in fewer iterations (11–17 vs 21–29). Final result is the same when n_init ≥ 10. |
| `max_iter` | 10, 100, 300 | 10 is too small (83% of runs stopped before converging). 100 and 300 give identical results. |
| `algorithm` | lloyd, elkan | Identical clusters in all 270 pairs. |

The best k = 5 setting selected by silhouette (`init=random, n_init=20, max_iter=300`) gives **the same clusters as the base model**, so the remaining error comes from the features, not from the K-Means parameters.

<table>
  <tr>
    <td align="center" width="33%"><img src="figures/9_tuning_scaler_k.png" alt="Effect of scaler and k"></td>
    <td align="center" width="33%"><img src="figures/11_tuning_stability.png" alt="Stability over 10 random seeds"></td>
    <td align="center" width="33%"><img src="figures/12_crosstab_tuned.png" alt="True label vs cluster for the tuned model"></td>
  </tr>
  <tr>
    <td align="center"><b>Scaler and k</b><br/>A high silhouette (robust) does not always mean clusters that match the labels.</td>
    <td align="center"><b>Stability over 10 seeds</b><br/>n_init = 1 depends on luck. n_init ≥ 10 gives almost the same result for every seed.</td>
    <td align="center"><b>Tuned model (k = 5)</b><br/>Same groups as the base model, only the cluster numbers change.</td>
  </tr>
</table>

---

## Tech Stack

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![SciPy](https://img.shields.io/badge/SciPy-8CAAE6?style=for-the-badge&logo=scipy&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?style=for-the-badge&logo=python&logoColor=white)

## Installation on Windows

Run the following PowerShell commands from the project root. Use **64-bit Python 3.10**.

### 1. Set Up Python

```powershell
py -3.10 --version
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
```

### 2. Install Dependencies

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 3. Add the Dataset

Download the dataset from [Kaggle](https://www.kaggle.com/datasets/quands/eeg-dataset) and put the five folders here:

```text
EEG-Dataset/F, EEG-Dataset/N, EEG-Dataset/O, EEG-Dataset/S, EEG-Dataset/Z
```

### 4. Run the Project

```powershell
.\.venv\Scripts\python.exe k_cluster_run.py
```

This runs all steps in order: `load_data` → `preprocess` → `k_mean` → `evaluation` → `tune_kmean` → `plot_result`. Each script can also be run alone in the same order. The `.csv` results are saved in `results/` and the figures in `figures/`. `results/eeg_raw.csv` (about 12 MB) is not in the repository because `load_data.py` creates it again.

## Summary

K-Means finds three main brain states without labels: healthy (A + B, 183/200), interictal (C + D, 177/200) and seizure (E, 94/100). With k = 2 it separates seizure from non-seizure with 94.4% purity, so it is useful as a first step for finding abnormal EEG segments. It cannot separate A from B or C from D because their features are very similar. Fine-tuning shows that the scaler, k and n_init matter, while max_iter (≥ 100) and the algorithm do not change the result. Better features (for example, wavelet features) or supervised models would be needed to separate all five sets.

**Reference:** Andrzejak, R. G., Lehnertz, K., Mormann, F., Rieke, C., David, P., & Elger, C. E. (2001). Indications of nonlinear deterministic and finite-dimensional structures in time series of brain electrical activity: Dependence on recording region and brain state. *Physical Review E, 64*(6), 061907. https://doi.org/10.1103/PhysRevE.64.061907

---

⭐ Research • Teaching • Innovation
