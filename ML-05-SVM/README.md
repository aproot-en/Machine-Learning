# ML-05-SVM

Household Power Classification is a Python project that uses Support Vector Machine (SVM) to classify hourly electricity usage. It repeats the ML-04-KNN experiments with the same dataset, preprocessing, chronological split and four label schemes, and changes only the algorithm and its fine-tuned parameters. The project includes data loading, visualization, preprocessing, model training, parameter tuning, learning curves and testing. Results are saved as .csv files and displayed using graphs.

### Dataset and Experiment Setup

| Setting | Value |
| --- | --- |
| Dataset download | [Household Electric Power Consumption on Kaggle](https://www.kaggle.com/datasets/uciml/electric-power-consumption-data-set) |
| Raw data | 2,075,259 rows, one house in France, measured every minute (Dec 2006 - Nov 2010) |
| Input | `_data/household_power_consumption.txt`, semicolon-separated, DD/MM/YYYY dates |
| Missing values | 25,979 rows (about 1.25%) have missing numeric measurements; `?` and blanks are read as missing |
| Preprocessing | Hourly means; keep hours with at least 45 valid active-power minutes; 34,151 retained hours and 438 excluded hours |
| Model input | the same 9 hourly features used by KNN |
| Excluded inputs | Global_active_power creates labels only; Global_intensity is excluded because it closely tracks active power |
| Labels | Binary median, three quantile groups, four quantile groups, and three fixed-threshold groups |
| Train / Validation / Test | Chronological 60 / 20 / 20; 20,490 / 6,830 / 6,831 hours; no shuffling between splits |
| Scaling | Fitted on training data only, after median imputation |
| Algorithm | SVC, RBF kernel, one-vs-one for multiclass |
| Baseline | DummyClassifier predicting the most frequent training class |
| Fine-tuning | C = 0.1, 1, 10 and gamma = 0.01, 0.1, 1; 9 candidates per experiment, 36 in total; select by validation macro F1 |
| Learning curve | Selected C and gamma retrained on 10, 25, 50, 75 and 100% of training hours (random subsets, seed 42) |
| Metrics | Accuracy, macro precision, macro recall, macro F1, weighted F1, per-class metrics and confusion matrices |

The dataset has no behavior labels. This project creates usage-level labels to study patterns within one household. It classifies an observed hour rather than forecasting a future hour. The labels do not identify residents or prove which appliances are running.

## Project Structure

```text
ML-05-SVM/
|-- SVM_main.py                ## Runs the whole project
|-- _code/
|   |-- main.py                ## Coordinates all experiment steps
|   |-- prepare_data.py        ## Read, clean, aggregate and split
|   |-- train_svm.py           ## Create labels, fine-tune SVM, learning curves and evaluate
|   `-- plot_results.py        ## Result graphs, c_gamma_heatmap.png, learning_curves.png, workflow image
|-- _data/
|   |-- README.md              ## Dataset download and attribution
|   `-- household_power_consumption.txt  ## Local raw data, ignored by Git
|-- _evaluation/              ## Metrics, tuning, learning curves, thresholds and data checks
|-- _plot_result/             ## Generated PNG figures
|-- _result/                  ## Hourly data and test predictions
|-- requirements.txt          ## Python packages
|-- .gitignore                ## Ignore raw data and local environment files
`-- README.md
```

### Classification Performance

All scores below use the same 6,831-hour test period. Precision and recall are macro averages. Tables use scores from 0 to 1; graphs show percentages.

| SVM experiment | Selected parameters | Accuracy | Precision | Recall | F1 (macro) | Baseline accuracy | Baseline F1 (macro) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 classes, median | C=10, gamma=0.1 | 0.9154 | 0.9185 | 0.9141 | 0.9150 | 0.4843 | 0.3263 |
| 3 classes, quantiles | C=10, gamma=0.1 | 0.7626 | 0.7671 | 0.7811 | 0.7685 | 0.3022 | 0.1547 |
| 4 classes, quantiles | C=10, gamma=0.1 | 0.7003 | 0.6825 | 0.6949 | 0.6842 | 0.1900 | 0.0798 |
| 3 classes, fixed cuts | C=10, gamma=0.1 | 0.8675 | 0.8269 | 0.8077 | 0.8162 | 0.5785 | 0.2443 |

Each SVM model beats its own majority-class baseline. These experiments define different classification tasks, so their scores do not establish a universally best number of classes.

| Comparison with KNN (test) | KNN accuracy | SVM accuracy | KNN F1 (macro) | SVM F1 (macro) |
| --- | ---: | ---: | ---: | ---: |
| 2 classes, median | 0.9088 | 0.9154 | 0.9083 | 0.9150 |
| 3 classes, quantiles | 0.7154 | 0.7626 | 0.7210 | 0.7685 |
| 4 classes, quantiles | 0.6403 | 0.7003 | 0.6370 | 0.6842 |
| 3 classes, fixed cuts | 0.8517 | 0.8675 | 0.7927 | 0.8162 |

KNN values come from ML-04-KNN, which uses the same splits and labels. Differences come from one run each, without repeated seeds or confidence intervals.

| Class: three-quantile SVM | Precision | Recall | F1 | Test support |
| --- | ---: | ---: | ---: | ---: |
| Low | 0.6680 | 0.8360 | 0.7426 | 1,933 |
| Medium | 0.7680 | 0.6260 | 0.6897 | 2,834 |
| High | 0.8654 | 0.8813 | 0.8733 | 2,064 |

The three-quantile model reaches 76.26% accuracy with C=10, gamma=0.1. Medium is its hardest class (F1 = 0.6897) and High its easiest (F1 = 0.8733); 777 actual Medium hours are classified as Low and 283 as High. Only 26 test hours are confused directly between Low and High.

<table>
  <tr>
    <td align="center" width="50%"><img src="_plot_result/confusion_matrices.png" alt="Test confusion matrices"></td>
    <td align="center" width="50%"><img src="_plot_result/class_distribution.png" alt="Class distributions"></td>
  </tr>
  <tr>
    <td align="center"><b>Test confusion matrices (%)</b><br/>Each actual-class row is normalized to 100%.</td>
    <td align="center"><b>Class distributions (%)</b><br/>Each split totals 100%. Training quantiles give approximately balanced training classes.</td>
  </tr>
</table>

### Fine-Tuning SVM Parameters

SVM finds a decision boundary with the widest possible margin between classes. The RBF kernel lets that boundary curve in the original feature space. `C` controls how strongly training errors are penalized: small C gives a softer, smoother boundary; large C fits the training data more closely. `gamma` controls the kernel width: small gamma gives broad, smooth influence; large gamma gives very local influence and can overfit. Features are standardized first because the RBF kernel depends on distances.

| Candidate | Binary median | Three quantiles | Four quantiles | Three fixed |
| --- | ---: | ---: | ---: | ---: |
| C=0.1, gamma=0.01 | 0.9181 | 0.7039 | 0.6256 | 0.7744 |
| C=0.1, gamma=0.1 | 0.9186 | 0.7556 | 0.6518 | 0.7955 |
| C=0.1, gamma=1 | 0.8966 | 0.7052 | 0.5856 | 0.6565 |
| C=1, gamma=0.01 | 0.9177 | 0.7442 | 0.6435 | 0.7930 |
| C=1, gamma=0.1 | 0.9242 | 0.7699 | 0.6680 | 0.8009 |
| C=1, gamma=1 | 0.9207 | 0.7535 | 0.6459 | 0.7922 |
| C=10, gamma=0.01 | 0.9185 | 0.7587 | 0.6599 | 0.7965 |
| C=10, gamma=0.1 | **0.9256** | **0.7770** | **0.6756** | **0.8022** |
| C=10, gamma=1 | 0.9071 | 0.7328 | 0.6231 | 0.7615 |

The table reports validation macro F1 for all 9 candidates; bold marks the selected value in each experiment. Selection never uses the test period.

Across candidates, validation macro F1 varies by 2.9, 7.3, 9.0, 14.6 percentage points (binary median, three quantiles, four quantiles, three fixed). Some selected values lie at the edge of the tested range: C = 10 (binary_median); C = 10 (three_quantiles); C = 10 (four_quantiles); C = 10 (three_fixed). A wider search could find a better value, so these are not proven optimal.

### Learning Curves

SVM is not trained epoch by epoch, so its learning curve varies the training-set size instead of the number of epochs. A large gap between training and validation F1 indicates variance (overfitting); two curves that are both low and close indicate bias. Values are in [learning_curve.csv](_evaluation/learning_curve.csv).

| Experiment | Validation F1 at 10% | Validation F1 at 100% | Train-validation gap at 10% | Gap at 100% |
| --- | ---: | ---: | ---: | ---: |
| binary_median | 0.9179 | 0.9256 | +0.0034 | -0.0157 |
| three_quantiles | 0.7466 | 0.7770 | +0.0446 | -0.0128 |
| four_quantiles | 0.6373 | 0.6756 | +0.0996 | +0.0229 |
| three_fixed | 0.7686 | 0.8022 | +0.0822 | +0.0099 |
With more training hours, validation macro F1 rises in every experiment. At full size the training-validation gap is at most 0.0229 in absolute value, so the selected SVMs are not strongly overfitting. The gap shrinks from 10% to 100% in three_quantiles, four_quantiles, three_fixed. From 50% to 100% of the training data, validation macro F1 improves by at most 1.2 percentage points, so more data of the same kind is likely to add only small gains. A negative gap means the validation period was slightly easier to classify than the training rows.

![C and gamma grid](_plot_result/c_gamma_heatmap.png)

**C and gamma grid.** Validation macro F1 (%) for every C and gamma pair in each experiment.

![Learning curve (training size)](_plot_result/learning_curves.png)

**Learning curve (training size).** SVM has no epochs, so the learning curve shows macro F1 as the number of training hours grows, using the selected C and gamma.

<table>
  <tr>
    <td align="center" width="50%"><img src="_plot_result/parameter_comparison.png" alt="Validation macro F1 per candidate"></td>
    <td align="center" width="50%"><img src="_plot_result/experiment_comparison.png" alt="Test macro F1 and baseline"></td>
  </tr>
  <tr>
    <td align="center"><b>Parameter selection</b><br/>Validation macro F1 for every candidate.</td>
    <td align="center"><b>SVM and baseline</b><br/>SVM improves test macro F1 over its majority baseline in every experiment.</td>
  </tr>
</table>

## Workflow

The workflow is also available as a [PNG image](_plot_result/workflow.png).

| Split | Hours | First timestamp | Last timestamp |
| --- | ---: | --- | --- |
| Training | 20,490 | 2006-12-16 18:00 | 2009-04-21 10:00 |
| Validation | 6,830 | 2009-04-21 11:00 | 2010-02-05 03:00 |
| Test | 6,831 | 2010-02-05 04:00 | 2010-11-26 20:00 |

![Power timeline and split boundaries](_plot_result/power_timeline.png)

## Output Files

| Location | Contents |
| --- | --- |
| `_result/hourly_data.csv` | Retained hourly measurements, features and split names |
| `_result/test_predictions.csv` | Timestamp, active power and actual/predicted classes for all experiments |
| `_evaluation/experiment_summary.csv` | Selected parameters, validation, test and baseline scores |
| `_evaluation/parameter_comparison.csv` | Validation scores for all 36 C and gamma candidates |
| `_evaluation/learning_curve.csv` | Training and validation macro F1 / accuracy for each training-set size |
| `_evaluation/label_thresholds.csv` | Full-precision boundaries in kW |
| `_evaluation/class_distribution.csv` | Class counts by experiment and split |
| `_evaluation/*_report.csv` | Per-class precision, recall, F1 and support; aggregate metrics |
| `_evaluation/*_confusion_matrix.csv` | Raw counts: actual classes in rows, predicted classes in columns |
| `_evaluation/data_quality.csv` | Raw rows, invalid/duplicate timestamps and hourly retention counts |
| `_evaluation/missing_values.csv` | Missing minute measurements by numeric column |
| `_evaluation/data_splits.csv` | Split sizes and timestamp ranges |
| `_plot_result/*.png` | Eight figures: workflow, timeline, parameter comparison, C-gamma heatmap, learning curve, experiment comparison, class distributions and confusion matrices |

Accuracy measures the proportion of correct predictions. Precision measures how often a predicted class is correct; recall measures how many actual members are found. F1 combines precision and recall. Macro F1 weights classes equally; weighted F1 weights them by support.

## Tech Stack

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?style=for-the-badge&logo=python&logoColor=white)

## Installation on Windows

Run these PowerShell commands from `D:\Code_ML\ML-05-SVM`. The recorded experiment used Python 3.10.20 and the package versions in `requirements.txt`.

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

The program reads this TXT directly and does not download it automatically. The file (about 126.8 MiB) is excluded by `.gitignore` because GitHub blocks regular Git files larger than 100 MiB. Dataset attribution is in [_data/README.md](_data/README.md).

### 4. Run

```powershell
.\.venv\Scripts\python.exe SVM_main.py
```

If your current Python environment already has the dependencies:

```powershell
python SVM_main.py
```

The entry point prepares data, runs all four experiments and writes all results. Output directories are created automatically; reruns overwrite generated files. Graphs are saved without opening interactive windows. SVM training time grows faster than linearly with the number of training rows; the recorded full run took about 12 minutes on a CPU.

## Summary

SVM classifies observed hourly usage into three quantile-based levels with 76.26% accuracy and macro F1 = 0.7685 (+4.76 percentage points of macro F1 compared with KNN's 0.7210). High has the strongest F1 (0.8733), while Medium is hardest (0.6897). Every selected SVM model improves over its own majority baseline.

The fixed-cut task reaches 86.75% accuracy, but Low dominates its test hours, so macro F1 = 0.8162 gives useful additional context. Different label tasks should not be ranked by accuracy alone.

The chronological split tests classification in a later period of the same household, not future-hour forecasting or generalization to other homes. Each configuration was run once with a fixed seed; repeated runs, more households and several time-based validation windows would support stronger conclusions. If active power is already available, applying the label rule directly gives the category; the model here demonstrates learning that category from related measurements.

## References

[1] UCI Machine Learning. [Household Electric Power Consumption](https://www.kaggle.com/datasets/uciml/electric-power-consumption-data-set). Kaggle dataset download page used for this project.

[2] Hebrail, G. and Berard, A. (2006). [Individual Household Electric Power Consumption](https://doi.org/10.24432/C58K54). UCI Machine Learning Repository. Dataset license: CC BY 4.0.

[3] Cortes, C. and Vapnik, V. (1995). Support-vector networks. *Machine Learning*, 20(3), 273-297.

[4] scikit-learn developers. [SVC documentation](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVC.html).

[5] [Experiment summary](_evaluation/experiment_summary.csv), [parameter comparison](_evaluation/parameter_comparison.csv) and [three-quantile classification report](_evaluation/three_quantiles_report.csv). Local results generated by `SVM_main.py`.

---

Research | Teaching | Innovation
