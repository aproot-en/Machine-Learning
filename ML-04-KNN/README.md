# ML-04-KNN

Household Power Classification is a Python project that uses K-Nearest Neighbors (KNN) to classify hourly electricity usage. It compares two, three and four usage levels, including three levels with fixed power thresholds. The project includes data loading, visualization, preprocessing, model training, parameter tuning and testing. Results are saved as `.csv` files and displayed using graphs.

### Dataset and Experiment Setup

| Setting | Value |
| --- | --- |
| Dataset download | [Household Electric Power Consumption on Kaggle](https://www.kaggle.com/datasets/uciml/electric-power-consumption-data-set) |
| Original source | [Individual Household Electric Power Consumption, UCI](https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption) |
| Raw data | 2,075,259 rows, one house in France, measured every minute (Dec 2006 - Nov 2010) |
| Input | `_data/household_power_consumption.txt`, semicolon-separated, DD/MM/YYYY dates |
| Missing values | 25,979 rows (about 1.25%) have missing numeric measurements; `?` and blanks are read as missing |
| Preprocessing | Hourly means; keep hours with at least 45 valid active-power minutes; 34,151 retained hours and 438 excluded hours |
| Missing feature handling | Hourly means skip missing values; any remaining missing inputs use training-set medians |
| Features | 9 features: Global_reactive_power, Voltage, Sub_metering_1-3, hour_sin, hour_cos, weekday_sin, weekday_cos |
| Excluded inputs | Global_active_power creates labels only; Global_intensity is excluded because it closely tracks active power |
| Labels | Binary median, three quantile groups, four quantile groups, and three fixed-threshold groups |
| Train / Validation / Test | Chronological 60 / 20 / 20; 20,490 / 6,830 / 6,831 hours; no shuffling |
| Scaling | StandardScaler fitted on training data only, after median imputation |
| Algorithm | KNeighborsClassifier, Euclidean distance, uniform voting |
| Baseline | DummyClassifier predicting the most frequent training class |
| Tuning | K = 3, 5, 7, 11, 15, 21; 24 candidates across 4 experiments; select by validation macro F1 |
| Metrics | Accuracy, macro precision, macro recall, macro F1, weighted F1, per-class metrics and confusion matrices |

The dataset has no behavior labels. This project creates usage-level labels to study patterns within one household. It classifies an observed hour rather than forecasting a future hour. The labels do not identify residents or prove which appliances are running.

### Input Columns

| Column | Description and unit | Use |
| --- | --- | --- |
| Date | Calendar date, DD/MM/YYYY | Timestamp and weekday |
| Time | Clock time, HH:MM:SS | Timestamp and hour |
| Global_active_power | Mean active power, kW | Label creation only |
| Global_reactive_power | Mean reactive power; UCI reports kW | Model input |
| Voltage | Mean voltage, V | Model input |
| Global_intensity | Mean current, A | Excluded from inputs |
| Sub_metering_1 | Kitchen active energy, Wh per minute | Model input |
| Sub_metering_2 | Laundry-room active energy, Wh per minute | Model input |
| Sub_metering_3 | Water-heater and air-conditioner active energy, Wh per minute | Model input |

The program averages numeric measurements within each hour. Sub-meter features therefore represent average Wh per observed minute, not total hourly energy. Active power remains an hourly mean in kW. Cyclic time features keep neighboring times, such as 23:00 and 00:00, close together.

### Label Definitions

| Experiment | Classes | Boundaries in kW |
| --- | --- | --- |
| `binary_median` | Low, High | 0.823483 |
| `three_quantiles` | Low, Medium, High | 0.391644, 1.405422 |
| `four_quantiles` | Very Low, Low, High, Very High | 0.320608, 0.823483, 1.649317 |
| `three_fixed` | Low, Medium, High | 1.000000, 2.000000 |

Quantile boundaries are calculated from training active power and reused unchanged on validation and test data. A value equal to a boundary enters the higher class. The fixed scheme means Low < 1 kW, Medium from 1 to < 2 kW, and High >= 2 kW. These fixed cuts are classroom choices, not official efficiency standards. Exact values are in [label_thresholds.csv](_evaluation/label_thresholds.csv).

## Project Structure

```text
ML-04-KNN/
|-- KNN_main.py                ## Runs the whole project
|-- _code/
|   |-- main.py                ## Coordinates all experiment steps
|   |-- prepare_data.py        ## Read, clean, aggregate and split
|   |-- train_knn.py           ## Create labels, select K and evaluate
|   `-- plot_results.py        ## Result graphs and workflow image
|-- _data/
|   |-- README.md              ## Dataset download and attribution
|   `-- household_power_consumption.txt  ## Local raw data, ignored by Git
|-- _evaluation/              ## Metrics, tuning, thresholds and data checks
|-- _plot_result/             ## Generated PNG figures
|-- _result/                  ## Hourly data and test predictions
|-- requirements.txt          ## Python packages
|-- .gitignore                ## Ignore raw data and local environment files
`-- README.md
```

Run `KNN_main.py` to execute the complete workflow. Files inside `_code` provide functions called by the main program; they are not separate command-line stages. English Python comments begin with `##`. The experiment does not save trained model files.

### Classification Performance

All scores below use the same 6,831-hour test period. Precision and recall are macro averages. Performance tables and metric CSV files use scores from 0 to 1; performance graphs display the equivalent percentages from 0 to 100.

| KNN experiment | Selected K | Accuracy | Precision | Recall | F1 (macro) | Baseline accuracy | Baseline F1 (macro) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 classes, median | 21 | 0.9088 | 0.9127 | 0.9073 | 0.9083 | 0.4843 | 0.3263 |
| 3 classes, quantiles | 11 | 0.7154 | 0.7272 | 0.7436 | 0.7210 | 0.3022 | 0.1547 |
| 4 classes, quantiles | 21 | 0.6403 | 0.6437 | 0.6627 | 0.6370 | 0.1900 | 0.0798 |
| 3 classes, fixed cuts | 21 | 0.8517 | 0.7996 | 0.7892 | 0.7927 | 0.5785 | 0.2443 |

Each KNN model beats its own majority-class baseline. These experiments define different classification tasks, so their scores do not establish a universally best number of classes.

| Class: three-quantile KNN | Precision | Recall | F1 | Test support |
| --- | ---: | ---: | ---: | ---: |
| Low | 0.6012 | 0.8541 | 0.7057 | 1,933 |
| Medium | 0.7420 | 0.5124 | 0.6061 | 2,834 |
| High | 0.8383 | 0.8643 | 0.8511 | 2,064 |

The three-quantile model reaches 71.54% accuracy with K = 11. Medium is its hardest class, with F1 = 0.6061; 1,045 actual Medium hours are classified as Low. Only 57 test hours are confused directly between Low and High.

<table>
  <tr>
    <td align="center" width="50%"><img src="_plot_result/confusion_matrices.png" alt="Test confusion matrices for all four KNN experiments"></td>
    <td align="center" width="50%"><img src="_plot_result/class_distribution.png" alt="Class proportions in training, validation and test data"></td>
  </tr>
  <tr>
    <td align="center"><b>Test confusion matrices (%)</b><br/>Each actual-class row is normalized to 100%. Colors use a shared 0-100% range. The three-quantile task has many Medium-to-Low errors.</td>
    <td align="center"><b>Class distributions (%)</b><br/>Each split totals 100%. Training quantiles give approximately balanced training classes; later proportions can change.</td>
  </tr>
</table>

### Fine-Tuning KNN Parameters

KNN stores training examples and predicts the majority class among the K nearest examples. Distances are computed after scaling so measurements with larger numeric units do not dominate automatically. Smaller K follows local variation; larger K makes smoother decisions.

| Parameter | Values tested or used | Role |
| --- | --- | --- |
| `n_neighbors` | 3, 5, 7, 11, 15, 21 | Tuned separately for each label experiment |
| `weights` | `uniform`, fixed | Each neighbor has one vote |
| `metric` | `euclidean`, fixed | Distance between standardized feature vectors |
| Imputation | Training median, fixed | Fills remaining missing feature values |
| Scaling | StandardScaler, fixed | Uses training means and standard deviations |
| Selection metric | Validation macro F1 | Weights classes equally; ties choose smaller K |

| K | Binary median | Three quantiles | Four quantiles | Three fixed |
| --- | ---: | ---: | ---: | ---: |
| 3 | 0.9045 | 0.7111 | 0.5934 | 0.7662 |
| 5 | 0.9140 | 0.7205 | 0.6222 | 0.7795 |
| 7 | 0.9179 | 0.7291 | 0.6185 | 0.7821 |
| 11 | 0.9219 | **0.7368** | 0.6301 | 0.7882 |
| 15 | 0.9223 | 0.7367 | 0.6369 | 0.7908 |
| 21 | **0.9238** | 0.7348 | **0.6405** | **0.7918** |

The table reports validation macro F1 on a 0-1 scale; the K comparison graph shows the same scores as percentages on a 0-100% axis. K = 11 is selected for three quantile groups; K = 21 is selected for the other tasks. Larger K does not always improve results: three-quantile performance peaks at K = 11 within this search. Three tasks select the largest tested K, so a wider search could be useful; K = 21 is not proven globally optimal.

<table>
  <tr>
    <td align="center" width="50%"><img src="_plot_result/k_comparison.png" alt="Validation macro F1 versus K"></td>
    <td align="center" width="50%"><img src="_plot_result/experiment_comparison.png" alt="Test macro F1 of KNN and its baseline"></td>
  </tr>
  <tr>
    <td align="center"><b>K selection</b><br/>Choose K using validation data within each experiment.</td>
    <td align="center"><b>KNN and baseline</b><br/>KNN improves test macro F1 over its corresponding majority baseline in every experiment.</td>
  </tr>
</table>

## Workflow

1. Read minute data and convert missing markers to missing values.
2. Parse timestamps, sort records and check duplicates. The supplied file has no invalid or duplicate timestamps.
3. Calculate hourly means and remove hours with fewer than 45 valid active-power measurements. No interpolation is used.
4. Split retained hours chronologically, then calculate the training label boundaries.
5. Fit the median imputer, scaler and candidate KNN models on training data only.
6. Choose K using validation macro F1 within each label experiment.
7. Evaluate the selected model and baseline on the test period. Models are not refitted on validation data.
8. Save CSV results, predictions and PNG graphs.

```mermaid
flowchart TD
    A[Read minute data] --> B[Parse dates and check missing values and duplicates]
    B --> C[Hourly means: at least 45 valid power minutes]
    C --> D[Chronological train / validation / test split]
    D --> E[Create four label schemes using training or fixed cuts]
    E --> F[Fit training median imputer and scaler]
    F --> G[Train KNN for a candidate K]
    G --> H[Measure validation macro F1]
    H --> I{More K values?}
    I -->|Yes| G
    I -->|No| J[Select best K for each label scheme]
    J --> K[Evaluate selected KNN and baseline on test data]
    K --> L[Export CSV tables, predictions and graphs]
```

The workflow is also available as a [PNG image](_plot_result/workflow.png).

| Split | Hours | First timestamp | Last timestamp |
| --- | ---: | --- | --- |
| Training | 20,490 | 2006-12-16 18:00 | 2009-04-21 10:00 |
| Validation | 6,830 | 2009-04-21 11:00 | 2010-02-05 03:00 |
| Test | 6,831 | 2010-02-05 04:00 | 2010-11-26 20:00 |

![Power timeline and split boundaries](_plot_result/power_timeline.png)

## Tech Stack

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?style=for-the-badge&logo=python&logoColor=white)

## Installation on Windows

Run these PowerShell commands from `D:\Code_ML\ML-04-KNN`. The recorded experiment used Python 3.10.20 and the package versions in `requirements.txt`.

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

Download [Household Electric Power Consumption from Kaggle](https://www.kaggle.com/datasets/uciml/electric-power-consumption-data-set), unzip it and place the original TXT here:

```text
_data/household_power_consumption.txt
```

### 4. Run

```powershell
.\.venv\Scripts\python.exe KNN_main.py
```

If your current Python environment already has the dependencies:

```powershell
python KNN_main.py
```

The entry point prepares data, runs all four experiments and writes all results. Output directories are created automatically; reruns overwrite generated files. Graphs are saved without opening interactive windows. Runtime depends on the computer; the experiment uses the full dataset.

## Summary

KNN classifies observed hourly usage into three quantile-based levels with 71.54% accuracy and macro F1 = 0.7210. High has the strongest F1 (0.8511), while Medium is hardest (0.6061). Additional binary, four-class and fixed-cut experiments show how boundaries affect class balance and classification difficulty. Every selected KNN improves over its own majority baseline.

The fixed-cut task reaches 85.17% accuracy, but Low accounts for 57.85% of its test hours, so macro F1 = 0.7927 gives useful additional context. Different label tasks should not be ranked by accuracy alone. No feature-importance experiment was performed, so these results do not establish which input is most useful.

The chronological split tests classification in a later period of the same household, not future-hour forecasting or generalization to other homes. Neighboring hours may remain correlated; missing periods can bias the sample. Independent behavior labels, additional households, multiple time-based validation windows and a wider K search would support stronger conclusions. If active power is already available, applying the label rule directly gives the category; KNN here demonstrates learning that category from related measurements.

## References

[1] UCI Machine Learning. [Household Electric Power Consumption](https://www.kaggle.com/datasets/uciml/electric-power-consumption-data-set). Kaggle dataset download page used for this project.

[2] Hebrail, G. and Berard, A. (2006). [Individual Household Electric Power Consumption](https://doi.org/10.24432/C58K54). UCI Machine Learning Repository. Dataset license: CC BY 4.0.

[3] [Experiment summary](_evaluation/experiment_summary.csv), [K selection results](_evaluation/k_comparison.csv) and [three-quantile classification report](_evaluation/three_quantiles_report.csv). Local results generated by `KNN_main.py`.

---

Research | Teaching | Innovation
