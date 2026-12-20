# ML-06-NN

Household Power Classification is a Python project that uses a fully connected Neural Network (multilayer perceptron, MLP) to classify hourly electricity usage. It repeats the ML-04-KNN experiments with the same dataset, preprocessing, chronological split and four label schemes, and changes only the algorithm and its fine-tuned parameters. The project includes data loading, visualization, preprocessing, model training, parameter tuning, learning curves and testing. Results are saved as `.csv` files and displayed using graphs.

### Dataset and Experiment Setup

| Setting | Value |
| --- | --- |
| Dataset download | [Household Electric Power Consumption on Kaggle](https://www.kaggle.com/datasets/uciml/electric-power-consumption-data-set) |
| Original source | [Individual Household Electric Power Consumption, UCI](https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption) |
| Raw data | 2,075,259 rows, one house in France, measured every minute (Dec 2006 - Nov 2010) |
| Input | `_data/household_power_consumption.txt`, semicolon-separated, DD/MM/YYYY dates |
| Missing values | 25,979 rows (about 1.25%) have missing numeric measurements; `?` and blanks are read as missing |
| Preprocessing | Hourly means; keep hours with at least 45 valid active-power minutes; 34,151 retained hours and 438 excluded hours |
| Model input | the same 9 hourly features used by KNN |
| Excluded inputs | Global_active_power creates labels only; Global_intensity is excluded because it closely tracks active power |
| Labels | Binary median, three quantile groups, four quantile groups, and three fixed-threshold groups |
| Train / Validation / Test | Chronological 60 / 20 / 20; 20,490 / 6,830 / 6,831 hours; no shuffling between splits |
| Scaling | Fitted on training data only, after median imputation |
| Algorithm | MLPClassifier: 9 inputs -> 64 ReLU -> 32 ReLU -> softmax; Adam, batch 256, L2 alpha = 0.0001 |
| Baseline | DummyClassifier predicting the most frequent training class |
| Fine-tuning | Adam learning rate = 0.0001, 0.0005, 0.001, 0.005, 0.01; 5 candidates per experiment, 20 in total; select by validation macro F1 |
| Training loop | Up to 100 epochs (one `partial_fit` pass per epoch); loss and accuracy recorded every epoch |
| Early stopping | Last 10% of the training period is a holdout; stop after 10 epochs without lower holdout loss and restore the best epoch |
| Metrics | Accuracy, macro precision, macro recall, macro F1, weighted F1, per-class metrics and confusion matrices |

The dataset has no behavior labels. This project creates usage-level labels to study patterns within one household. It classifies an observed hour rather than forecasting a future hour. The labels do not identify residents or prove which appliances are running.

## Project Structure

```text
ML-06-NN/
|-- NN_main.py                 ## Runs the whole project
|-- _code/
|   |-- main.py                ## Coordinates all experiment steps
|   |-- prepare_data.py        ## Read, clean, aggregate and split
|   |-- train_nn.py            ## Create labels, fine-tune NN, learning curves and evaluate
|   `-- plot_results.py        ## Result graphs, learning_curves_*.png, workflow image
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

Run `NN_main.py` to execute the complete workflow. Files inside `_code` provide functions called by the main program. English Python comments begin with `##`. The experiment does not save trained model files.

### Classification Performance

All scores below use the same 6,831-hour test period. Precision and recall are macro averages. Tables use scores from 0 to 1; graphs show percentages.

| NN experiment | Selected parameters | Accuracy | Precision | Recall | F1 (macro) | Baseline accuracy | Baseline F1 (macro) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 classes, median | lr=0.01 | 0.9185 | 0.9198 | 0.9176 | 0.9182 | 0.4843 | 0.3263 |
| 3 classes, quantiles | lr=0.005 | 0.7566 | 0.7572 | 0.7724 | 0.7615 | 0.3022 | 0.1547 |
| 4 classes, quantiles | lr=0.01 | 0.6822 | 0.6661 | 0.6948 | 0.6681 | 0.1900 | 0.0798 |
| 3 classes, fixed cuts | lr=0.005 | 0.8627 | 0.8075 | 0.8279 | 0.8132 | 0.5785 | 0.2443 |

Each NN model beats its own majority-class baseline. These experiments define different classification tasks, so their scores do not establish a universally best number of classes.

| Class: three-quantile NN | Precision | Recall | F1 | Test support |
| --- | ---: | ---: | ---: | ---: |
| Low | 0.6766 | 0.7838 | 0.7263 | 1,933 |
| Medium | 0.7509 | 0.6341 | 0.6876 | 2,834 |
| High | 0.8440 | 0.8992 | 0.8707 | 2,064 |

The three-quantile model reaches 75.66% accuracy with lr=0.005. Medium is its hardest class (F1 = 0.6876) and High its easiest (F1 = 0.8707); 697 actual Medium hours are classified as Low and 340 as High. Only 30 test hours are confused directly between Low and High.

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

### Fine-Tuning NN Parameters

The network passes the standardized features through two hidden layers with ReLU activations and a softmax output layer. Weights are updated by the Adam optimizer to reduce cross-entropy loss. The learning rate sets the size of each weight update: too small learns slowly, too large makes training noisy or stops at a worse point. The network structure is fixed so that the experiment isolates the effect of the learning rate.

| Parameter | Values tested or used | Role |
| --- | --- | --- |
| `learning_rate_init` | 0.0001, 0.0005, 0.001, 0.005, 0.01 | Adam step size, tuned per experiment |
| `hidden_layer_sizes` | (64, 32), fixed | Two hidden layers |
| `activation` | `relu`, fixed | Hidden-layer activation |
| `alpha` | 0.0001, fixed | L2 weight penalty |
| `batch_size` | 256, fixed | Rows per weight update |
| Epochs | Up to 100, patience 10 | Early stopping on holdout loss; best epoch restored |
| Selection metric | Validation macro F1 | Weights classes equally; ties keep the smaller learning rate |

| Candidate | Binary median | Three quantiles | Four quantiles | Three fixed |
| --- | ---: | ---: | ---: | ---: |
| lr=0.0001 | 0.9233 | 0.7537 | 0.6512 | 0.7952 |
| lr=0.0005 | 0.9254 | 0.7521 | 0.6643 | 0.8040 |
| lr=0.001 | 0.9242 | 0.7550 | 0.6649 | 0.8042 |
| lr=0.005 | 0.9279 | **0.7557** | 0.6684 | **0.8050** |
| lr=0.01 | **0.9288** | 0.7540 | **0.6736** | 0.8030 |

The table reports validation macro F1 for all 5 candidates; bold marks the selected value in each experiment. Selection never uses the test period.

Across candidates, validation macro F1 varies by 0.6, 0.4, 2.2, 1.0 percentage points (binary median, three quantiles, four quantiles, three fixed). In binary_median, three_quantiles, three_fixed, the spread is under 1.5 points, so the chosen value is only a weak preference over the others; repeated runs with other seeds would be needed to confirm it. Some selected values lie at the edge of the tested range: learning_rate = 0.01 (binary_median); learning_rate = 0.01 (four_quantiles). A wider search could find a better value, so these are not proven optimal.

| Learning rate | binary_median: best / trained epochs | three_quantiles: best / trained epochs | four_quantiles: best / trained epochs | three_fixed: best / trained epochs |
| --- | ---: | ---: | ---: | ---: |
| lr=0.0001 | 100 / 100 | 100 / 100 | 100 / 100 | 100 / 100 |
| lr=0.0005 | 99 / 100 | 100 / 100 | 100 / 100 | 73 / 83 |
| lr=0.001 | 50 / 60 | 59 / 69 | 43 / 53 | 59 / 69 |
| lr=0.005 | 7 / 17 | 34 / 44 | 64 / 74 | 22 / 32 |
| lr=0.01 | 16 / 26 | 32 / 42 | 23 / 33 | 16 / 26 |

The epoch limit is 100. With lr=0.0001, training reaches the limit in all four experiments, so that learning rate may still be improving when training ends. Other runs that reach the limit: lr=0.0005 (binary_median), lr=0.0005 (three_quantiles), lr=0.0005 (four_quantiles). Larger learning rates usually stop earlier, and their holdout curves fluctuate more from epoch to epoch.

### Learning Curves

Every epoch records training and holdout cross-entropy loss and accuracy for every learning rate. The holdout is the last 10% of the training period, so the validation period remains reserved for choosing the learning rate and the test period is used once. When training loss keeps falling while holdout loss rises, the model starts to overfit; early stopping restores the epoch with the lowest holdout loss. Training and holdout metrics are measured after each epoch; the logged loss is cross-entropy without the L2 penalty. All values are in [training_history.csv](_evaluation/training_history.csv).

![Loss for every learning rate](_plot_result/learning_curves_loss.png)

**Loss for every learning rate.** Solid lines: holdout loss; dashed lines: training loss.

![Accuracy for every learning rate](_plot_result/learning_curves_accuracy.png)

**Accuracy for every learning rate.** Solid lines: holdout accuracy; dashed lines: training accuracy.

![Selected learning rate](_plot_result/learning_curves_selected.png)

**Selected learning rate.** Training vs holdout loss and accuracy; the dashed vertical line marks the restored epoch.

<table>
  <tr>
    <td align="center" width="50%"><img src="_plot_result/parameter_comparison.png" alt="Validation macro F1 per candidate"></td>
    <td align="center" width="50%"><img src="_plot_result/experiment_comparison.png" alt="Test macro F1 and baseline"></td>
  </tr>
  <tr>
    <td align="center"><b>Parameter selection</b><br/>Validation macro F1 for every candidate.</td>
    <td align="center"><b>NN and baseline</b><br/>NN improves test macro F1 over its majority baseline in every experiment.</td>
  </tr>
</table>

## Tech Stack

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?style=for-the-badge&logo=python&logoColor=white)

## Installation on Windows

Run these PowerShell commands from `D:\Code_ML\ML-06-NN`. The recorded experiment used Python 3.10.20 and the package versions in `requirements.txt`.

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
.\.venv\Scripts\python.exe NN_main.py
```

If your current Python environment already has the dependencies:

```powershell
python NN_main.py
```

The entry point prepares data, runs all four experiments and writes all results. Output directories are created automatically; reruns overwrite generated files. Graphs are saved without opening interactive windows. The recorded full run took about one to two minutes on a CPU.

## Summary

NN classifies observed hourly usage into three quantile-based levels with 75.66% accuracy and macro F1 = 0.7615 (+4.05 percentage points of macro F1 compared with KNN's 0.7210). High has the strongest F1 (0.8707), while Medium is hardest (0.6876). Every selected NN model improves over its own majority baseline.

The fixed-cut task reaches 86.27% accuracy, but Low dominates its test hours, so macro F1 = 0.8132 gives useful additional context. Different label tasks should not be ranked by accuracy alone.

The chronological split tests classification in a later period of the same household, not future-hour forecasting or generalization to other homes. Each configuration was run once with a fixed seed; repeated runs, more households and several time-based validation windows would support stronger conclusions. If active power is already available, applying the label rule directly gives the category; the model here demonstrates learning that category from related measurements.

## References

[1] UCI Machine Learning. [Household Electric Power Consumption](https://www.kaggle.com/datasets/uciml/electric-power-consumption-data-set). Kaggle dataset download page used for this project.

[2] Hebrail, G. and Berard, A. (2006). [Individual Household Electric Power Consumption](https://doi.org/10.24432/C58K54). UCI Machine Learning Repository. Dataset license: CC BY 4.0.

[3] Kingma, D. P. and Ba, J. (2015). Adam: A method for stochastic optimization. *ICLR*.

[4] scikit-learn developers. [MLPClassifier documentation](https://scikit-learn.org/stable/modules/generated/sklearn.neural_network.MLPClassifier.html).

[5] [Experiment summary](_evaluation/experiment_summary.csv), [parameter comparison](_evaluation/parameter_comparison.csv) and [three-quantile classification report](_evaluation/three_quantiles_report.csv). Local results generated by `NN_main.py`.

---

Research | Teaching | Innovation
