

# ML-03-classification

Household Power Classification is a Python project that uses a Decision Tree to classify the hourly electric power usage of a house into three levels: Low, Medium and High. It includes data loading, data visualization, preprocessing, model training, parameter tuning and testing. The results are saved as .csv files and displayed using graphs.

### Dataset and Experiment Setup

| Setting | Value |
| --- | --- |
| Dataset | [Individual Household Electric Power Consumption (UCI)](https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption) |
| Raw data | 2,075,259 rows, one house in France, measured every 1 minute (Dec 2006 – Nov 2010) |
| Missing values | 25,979 rows (1.25%) marked as `?` → removed |
| Preprocessing | Resample 1-minute data to hourly average → 34,168 rows |
| Features | 9 features: Global_reactive_power, Voltage, Sub_metering_1–3 + time features (Hour, DayOfWeek, Month, IsWeekend) |
| Removed feature | Global_intensity (corr = 0.999 with Global_active_power, it would leak the answer) |
| Class label | Global_active_power split into 3 equal groups (tertiles): Low 0.124–0.406 kW · Medium 0.406–1.385 kW · High 1.385–6.561 kW |
| Train / Test | 80 / 20, stratified, random_state=42 (27,334 / 6,834 rows) |
| Algorithm | DecisionTreeClassifier, random_state=42 |
| Models | Baseline (default parameters) and Tuned (GridSearchCV) |
| Tuning | GridSearchCV, 5-fold stratified CV, 256 parameter sets, scoring = accuracy |
| Metrics | Accuracy, Precision, Recall, F1-score (macro), confusion matrix |

## Project Structure

```text
ML-03-Classification/
├── run_proj.py           # Runs the whole project.
├── load_data.py          # Step 1: txt file -> result_csv/01_data_summary.csv
├── plot_data.py          # Step 2: EDA graphs -> result_plot/02_*.png
├── preprocess.py         # Step 3: clean + features + label -> result_csv/train_data.csv, test_data.csv
├── decision_tree.py      # Step 4: baseline Decision Tree -> result_csv/04_*.csv, model/dt_base.pkl
├── fine_tune.py          # Step 5: GridSearchCV tuning -> result_csv/05_*.csv, model/dt_best.pkl
├── dt_test.py            # Step 6: test + compare models -> result_csv/06_*.csv, result_plot/06_*.png
├── requirements.txt      # Python packages
├── data_/                # Raw data: household_power_consumption.txt
├── result_csv/           # All output .csv files
├── result_plot/          # All output .png figures
└── model/                # Saved models (.pkl), created when running
```

Each file can run alone. If a file needs output from an earlier step (train/test files or a model), it runs that step first.

### Classification Performance

| Model | Accuracy | Precision | Recall | F1 (macro) | Depth | Leaves |
|---|---:|---:|---:|---:|---:|---:|
| Decision Tree, baseline | 0.754 | 0.755 | 0.754 | 0.754 | 35 | 4,648 |
| Decision Tree, tuned | **0.796** | **0.797** | **0.796** | **0.795** | **15** | **694** |

| Class (tuned) | Precision | Recall | F1 |
|---|---:|---:|---:|
| Low | 0.785 | 0.878 | 0.829 |
| Medium | 0.718 | 0.671 | 0.693 |
| High | 0.887 | 0.839 | 0.862 |

**Summary:** The tuned Decision Tree reaches 79.6% accuracy, 4.3% higher than the baseline, with a tree that is 7 times smaller. The baseline overfits (train accuracy = 1.000, test = 0.754).

<table>
  <tr>
    <td align="center" width="50%"><img src="result_plot/06_confusion_matrix_tuned.png" alt="Confusion matrix of the tuned model"></td>
    <td align="center" width="50%"><img src="result_plot/05_best_feature_importance.png" alt="Feature importance of the tuned model"></td>
  </tr>
  <tr>
    <td align="center"><b>Confusion matrix (tuned)</b><br/>Most errors are between neighbor classes. Low and High are almost never mixed up (42 of 6,834).</td>
    <td align="center"><b>Feature importance (tuned)</b><br/>Sub_metering_3 (water heater and air conditioner) is the most important feature (0.55), followed by Hour (0.11).</td>
  </tr>
</table>

---
### Fine-Tuning Decision Tree Parameters

| Parameter | Values tested | Effect on result |
|---|---|---|
| `max_depth` | 4, 6, 8, 10, 12, 15, 20, None | Biggest effect. Depth 4 gives 0.732 CV accuracy, depth 12–15 gives 0.792. Deeper trees overfit. |
| `min_samples_leaf` | 1, 5, 10, 20 | Larger leaves reduce overfitting. 20 is best (0.792 vs 0.790 for 1). |
| `min_samples_split` | 2, 10, 20, 50 | Almost no effect when `min_samples_leaf` is already large. |
| `criterion` | gini, entropy | Almost the same (0.7919 vs 0.7921). |

**Best parameters:** `criterion=entropy`, `max_depth=15`, `min_samples_leaf=20`, `min_samples_split=2` (CV accuracy = 0.792)

**Conclusion:** Limiting the tree size is the most important part of tuning. Accuracy stops improving after depth 12–15, while the train accuracy keeps going up (overfitting).

<table>
  <tr>
    <td align="center" width="50%"><img src="result_plot/05_depth_curve.png" alt="Accuracy vs max_depth"></td>
    <td align="center" width="50%"><img src="result_plot/06_compare_models.png" alt="Baseline vs tuned model"></td>
  </tr>
  <tr>
    <td align="center"><b>Accuracy vs max_depth</b><br/>The validation accuracy stops improving around depth 12–15, while the gap with train accuracy keeps growing.</td>
    <td align="center"><b>Baseline vs Tuned</b><br/>Tuning improves every metric on the test set.</td>
  </tr>
</table>

---

## Tech Stack

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?style=for-the-badge&logo=python&logoColor=white)
![seaborn](https://img.shields.io/badge/seaborn-4C72B0?style=for-the-badge&logo=python&logoColor=white)

## Installation on Windows

Run the following PowerShell commands from the project root. Use **64-bit Python 3.10**.

### 1. Set Up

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

Download the dataset from [UCI](https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption), unzip it and put the file here:

```text
data_/household_power_consumption.txt
```

The raw file (127 MB) is not included in this repository because it is larger than the GitHub file limit (100 MB).

### 4. Run

```powershell
.\.venv\Scripts\python.exe run_proj.py
```

Or run each step alone, for example:

```powershell
.\.venv\Scripts\python.exe fine_tune.py
.\.venv\Scripts\python.exe dt_test.py
```

## Summary

The Decision Tree classifies the hourly power usage into Low, Medium and High with 79.6% accuracy after tuning. Low and High are easy to separate, while Medium is the hardest class (F1 = 0.693) because it lies between the other two. The water heater and air conditioner meter (Sub_metering_3) and the hour of day are the most useful features. A train/test split by time (train on the first 80%, test on the last 20%) gives 77.9% accuracy, so the model still works on future data. Adding features from past hours or using ensemble models such as Random Forest may improve the results.

## References

[1] Zakariazadeh, A. (2022). Smart meter data classification using optimized random forest algorithm. *ISA Transactions, 126*, pp. 361–369. https://doi.org/10.1016/j.isatra.2021.07.051

[2] ELhadad, R., Tan, Y.-F., & Tan, W.-N. (2022). Anomaly prediction in electricity consumption using a combination of machine learning techniques. *International Journal of Technology, 13*(6), pp. 1317–1325. https://doi.org/10.14716/ijtech.v13i6.5931

[3] Ismail, L., Materwala, H., & Dankar, F. K. (2024). Machine learning data-driven residential load multi-level forecasting with univariate and multivariate time series models toward sustainable smart homes. *IEEE Access, 12*, pp. 55632–55668. https://doi.org/10.1109/ACCESS.2024.3383958

[4] Béraud, P., Rioux, M., Babany, M., de La Chevasnerie, P., Theis, D., Teodori, G., Pinguet, C., Rigaud, R., & Leclerc, F. (2024). An explainable machine learning approach for energy forecasting at the household level. *arXiv preprint* arXiv:2410.14416. https://doi.org/10.48550/arXiv.2410.14416

---

⭐ Research • Teaching • Innovation
