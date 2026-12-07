
# ML-02-Clustering

EEG Clustering is a Python project that uses K-Means to group EEG signals based on brain activity. It includes data loading, signal filtering, feature extraction, clustering, performance evaluation, and parameter tuning. The results are saved as .csv files and displayed using graphs.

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
|---|---|---:|---:|---:|---:|---:|
| K-Means, k = 5 | Set A–E | 0.358 | 1.033 | 0.425 | 0.559 | 0.586 |
| K-Means, k = 2 | Seizure vs non-seizure | **0.510** | **0.931** | **0.744** | **0.618** | **0.944** |

**Summary:** K-Means with k = 2 achieves better performance, with 94.4% purity when separating seizure and non-seizure signals.

<table>
  <tr>
    <td align="center" width="33%"><img src="figures/3_elbow.png" alt="Elbow method and silhouette score"></td>
    <td align="center" width="33%"><img src="figures/4_cluster_pca_k5.png" alt="PCA plot of true labels and K-Means clusters"></td>
  </tr>
  <tr>
    <td align="center"><b>Elbow and silhouette</b><br/>Silhouette is highest at k = 2 (0.51), so the data has two natural groups: seizure and non-seizure.</td>
    <td align="center"><b>PCA: true label vs K-Means (k = 5)</b><br/>The healthy, interictal and seizure groups separate clearly. A/B and C/D overlap.</td>
  </tr>
</table>

---
### Fine-Tuning K-Means Parameters

| Parameter | Values tested | Effect on result |
|---|---|---|
| `scaler` | standard, minmax, robust | Standard gives the best match with the true labels. |
| `n_clusters` | 2, 3, 4, 5, 6 | k = 2 is best for seizure detection. k = 4–5 is best for grouping the five EEG sets. |
| `n_init` | 1, 10, 20 | Higher values provide more stable results. |
| `init` | k-means++, random | k-means++ converges faster. |
| `max_iter` | 10, 100, 300 | 100 iterations are enough for convergence in this experiment. |
| `algorithm` | lloyd, elkan | Both algorithms give the same results. |

**Conclusion:** Fine-tuning gives the same clustering results as the base model. Improving feature extraction may be more effective than further tuning K-Means parameters.

<table>
  <tr>
    <td align="center" width="33%"><img src="figures/9_tuning_scaler_k.png" alt="Effect of scaler and k"></td>
    <td align="center" width="33%"><img src="figures/11_tuning_stability.png" alt="Stability over 10 random seeds"></td>
  </tr>
  <tr>
    <td align="center"><b>Scaler and k</b><br/>A high silhouette (robust) does not always mean clusters that match the labels.</td>
    <td align="center"><b>Stability over 10 seeds</b><br/>n_init = 1 depends on luck. n_init ≥ 10 gives almost the same result for every seed.</td>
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

### 2. Install

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 3. Dataset

Download the dataset from [Kaggle](https://www.kaggle.com/datasets/quands/eeg-dataset) and put the five folders here:

```text
EEG-Dataset/F, EEG-Dataset/N, EEG-Dataset/O, EEG-Dataset/S, EEG-Dataset/Z
```

### 4. Run the Project

```powershell
.\.venv\Scripts\python.exe k_cluster_run.py
```

## Summary

K-Means groups EEG signals into three main brain states: healthy, interictal, and seizure. With k = 2, it separates seizure and non-seizure signals with 94.4% purity. However, similar EEG signals are difficult to separate. Better feature extraction and parameter tuning may improve the results.

## References

**[1]** Andrzejak, R. G., Lehnertz, K., Mormann, F., Rieke, C., David, P., & Elger, C. E. (2001). Indications of nonlinear deterministic and finite-dimensional structures in time series of brain electrical activity: Dependence on recording region and brain state. *Physical Review E, 64*(6), 061907. https://doi.org/10.1103/PhysRevE.64.061907

**[2]** Kamakshi, K., & Rengaraj, A. (2024). Early detection of stress and anxiety based seizures in position data augmented EEG signal using hybrid deep learning algorithms. *IEEE Access, 12*, 35351–35365. https://doi.org/10.1109/ACCESS.2024.3365192

**[3]** Priya Dharsini, T., Yengkhom, E., Maitra, T., Majumdar, S., & Mythili, A. (2026). A multi-stage comparative evaluation of classical machine learning, boosting models and unsupervised clustering for EEG-based seizure analysis. In *2026 Twelfth International Conference on Bio Signals, Images, and Instrumentation (ICBSII)* (pp. 1–6). IEEE. https://doi.org/10.1109/ICBSII69710.2026.11479219

**[4]** Mesforoosh-M., A., Binafar, Y., & Akbarzadeh-T., M.-R. (2026). Interpretable K-means-based TSK fuzzy classification of EEG signals for seizure detection. In *2026 34th International Conference on Electrical Engineering (ICEE)* (pp. 1374–1378). IEEE. https://doi.org/10.1109/ICEE70628.2026.11710494
---

⭐ Research • Teaching • Innovation
