# ML-07-CNN: Household Power Classification

Household Power Classification is a Python project that uses a one-dimensional Convolutional Neural Network (1D CNN) to classify hourly electricity usage. It repeats the ML-04-KNN experiments with the same dataset, preprocessing, chronological split and four label schemes, and changes only the algorithm and its fine-tuned parameters. The project includes data loading, visualization, preprocessing, model training, parameter tuning, learning curves and testing. Results are saved as `.csv` files and displayed using graphs.

### Dataset and Experiment Setup

| Setting | Value |
| --- | --- |
| Dataset download | [Household Electric Power Consumption on Kaggle](https://www.kaggle.com/datasets/uciml/electric-power-consumption-data-set) |
| Original source | [Individual Household Electric Power Consumption, UCI](https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption) |
| Raw data | 2,075,259 rows, one house in France, measured every minute (Dec 2006 - Nov 2010) |
| Input | `_data/household_power_consumption.txt`, semicolon-separated, DD/MM/YYYY dates |
| Missing values | 25,979 rows (about 1.25%) have missing numeric measurements; `?` and blanks are read as missing |
| Preprocessing | Hourly means; keep hours with at least 45 valid active-power minutes; 34,151 retained hours and 438 excluded hours |
| Model input | a 60-minute sequence for every retained hour (60 time steps x 10 channels) |
| Excluded inputs | Global_active_power creates labels only; Global_intensity is excluded because it closely tracks active power |
| Labels | Binary median, three quantile groups, four quantile groups, and three fixed-threshold groups |
| Train / Validation / Test | Chronological 60 / 20 / 20; 20,490 / 6,830 / 6,831 hours; no shuffling between splits |
| Scaling | Fitted on training data only, after median imputation |
| Algorithm | Keras 1D CNN: Conv1D(32, 5) -> BatchNorm -> MaxPool(2) -> Conv1D(64, 5) -> BatchNorm -> GlobalAveragePooling -> Dropout 0.3 -> Dense 64 -> softmax; Adam, batch 128 |
| Baseline | DummyClassifier predicting the most frequent training class |
| Fine-tuning | Adam learning rate = 0.0001, 0.0005, 0.001, 0.005, 0.01; 5 candidates per experiment, 20 in total; select by validation macro F1 |
| Training loop | Up to 40 epochs; loss and accuracy recorded every epoch; seed 42 |
| Early stopping | Last 10% of the training period is a holdout (`validation_split=0.1`); patience 8 on holdout loss; best weights restored |
| Metrics | Accuracy, macro precision, macro recall, macro F1, weighted F1, per-class metrics and confusion matrices |

The dataset has no behavior labels. This project creates usage-level labels to study patterns within one household. It classifies an observed hour rather than forecasting a future hour. The labels do not identify residents or prove which appliances are running.

## Project Structure

```text
power_classification/
|-- CNN_main.py                ## Runs the whole project
|-- _code/
|   |-- main.py                ## Coordinates all experiment steps
|   |-- prepare_data.py        ## Read, clean, aggregate and split + minute sequences
|   |-- train_cnn.py           ## Create labels, fine-tune CNN, learning curves and evaluate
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

### Classification Performance

All scores below use the same 6,831-hour test period. Precision and recall are macro averages. Tables use scores from 0 to 1; graphs show percentages.

| CNN experiment | Selected parameters | Accuracy | Precision | Recall | F1 (macro) | Baseline accuracy | Baseline F1 (macro) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 classes, median | lr=0.0001 | 0.9234 | 0.9249 | 0.9226 | 0.9232 | 0.4843 | 0.3263 |
| 3 classes, quantiles | lr=0.005 | 0.7768 | 0.7767 | 0.7918 | 0.7815 | 0.3022 | 0.1547 |
| 4 classes, quantiles | lr=0.005 | 0.7172 | 0.6931 | 0.6951 | 0.6939 | 0.1900 | 0.0798 |
| 3 classes, fixed cuts | lr=0.005 | 0.8656 | 0.8197 | 0.8215 | 0.8185 | 0.5785 | 0.2443 |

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

### Fine-Tuning CNN Parameters

Instead of hourly means, each sample is the sequence of 60 minute-level measurements inside the hour. Convolution filters slide along time and learn short patterns, such as an appliance switching on; pooling and global average pooling summarize them for the whole hour. Channels: 5 standardized minute measurements (Global_reactive_power, Voltage, Sub_metering_1-3), 1 observed-minute mask, and the 4 cyclic hour/weekday features repeated across all 60 steps. Missing minutes are filled with training medians before standardization with training statistics. The network structure is fixed so that the experiment isolates the effect of the learning rate.

| Parameter | Values tested or used | Role |
| --- | --- | --- |
| Adam learning rate | 0.0001, 0.0005, 0.001, 0.005, 0.01 | Step size, tuned per experiment |
| Filters / kernel | 32 then 64 filters, kernel 5, fixed | Two convolution blocks |
| Dropout | 0.3, fixed | Regularization before the dense layer |
| Batch size | 128, fixed | Sequences per weight update |
| Epochs | Up to 40, patience 8 | Early stopping on holdout loss; best weights restored |
| Input | 60 x 10 per hour | Minute sequence, observed mask and time features |
| Selection metric | Validation macro F1 | Weights classes equally; ties keep the smaller learning rate |

| Candidate | Binary median | Three quantiles | Four quantiles | Three fixed |
| --- | ---: | ---: | ---: | ---: |
| lr=0.0001 | **0.9304** | 0.7862 | 0.6866 | 0.8092 |
| lr=0.0005 | 0.9301 | 0.8023 | 0.6793 | 0.8185 |
| lr=0.001 | 0.9290 | 0.8051 | 0.6949 | 0.8087 |
| lr=0.005 | 0.9295 | **0.8056** | **0.6993** | **0.8197** |
| lr=0.01 | 0.9248 | 0.7996 | 0.6822 | 0.8123 |

The table reports validation macro F1 for all 5 candidates; bold marks the selected value in each experiment. Selection never uses the test period.

Across candidates, validation macro F1 varies by 0.6, 1.9, 2.0, 1.1 percentage points (binary median, three quantiles, four quantiles, three fixed). In binary_median, three_fixed, the spread is under 1.5 points, so the chosen value is only a weak preference over the others; repeated runs with other seeds would be needed to confirm it. Some selected values lie at the edge of the tested range: learning_rate = 0.0001 (binary_median). A wider search could find a better value, so these are not proven optimal.

| Learning rate | binary_median: best / trained epochs | three_quantiles: best / trained epochs | four_quantiles: best / trained epochs | three_fixed: best / trained epochs |
| --- | ---: | ---: | ---: | ---: |
| lr=0.0001 | 36 / 40 | 40 / 40 | 37 / 40 | 37 / 40 |
| lr=0.0005 | 9 / 17 | 33 / 40 | 10 / 18 | 12 / 20 |
| lr=0.001 | 7 / 15 | 21 / 29 | 14 / 22 | 5 / 13 |
| lr=0.005 | 32 / 40 | 17 / 25 | 23 / 31 | 13 / 21 |
| lr=0.01 | 7 / 15 | 19 / 27 | 18 / 26 | 6 / 14 |

The epoch limit is 40. With lr=0.0001, training reaches the limit in all four experiments, so that learning rate may still be improving when training ends. Other runs that reach the limit: lr=0.005 (binary_median), lr=0.0005 (three_quantiles). Larger learning rates usually stop earlier, and their holdout curves fluctuate more from epoch to epoch.

Note: the selected model for `binary_median` (lr=0.0001) stopped at the epoch limit (lowest holdout loss at epoch 36). A larger epoch limit could change its score slightly.

### Learning Curves

Every epoch records training and holdout cross-entropy loss and accuracy for every learning rate. The holdout is the last 10% of the training period, so the validation period remains reserved for choosing the learning rate and the test period is used once. When training loss keeps falling while holdout loss rises, the model starts to overfit; early stopping restores the epoch with the lowest holdout loss. Keras reports training loss and accuracy as averages over each epoch in training mode (with dropout), while weights are still changing, so early in training they can be worse than the holdout values.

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
    <td align="center"><b>CNN and baseline</b><br/>CNN improves test macro F1 over its majority baseline in every experiment.</td>
  </tr>
</table>


## Tech Stack

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?style=for-the-badge&logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)

## Installation on Windows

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
.\.venv\Scripts\python.exe CNN_main.py
```

If your current Python environment already has the dependencies:

```powershell
python CNN_main.py
```

The entry point prepares data, runs all four experiments and writes all results. Output directories are created automatically; reruns overwrite generated files. Graphs are saved without opening interactive windows. TensorFlow 2.11+ does not use the GPU on native Windows, so training runs on the CPU; the recorded full run took about 12 minutes.

## Summary

CNN classifies observed hourly usage into three quantile-based levels with 77.68% accuracy and macro F1 = 0.7815 (+6.05 percentage points of macro F1 compared with KNN's 0.7210). High has the strongest F1 (0.8686), while Medium is hardest (0.7130). Every selected CNN model improves over its own majority baseline.

The fixed-cut task reaches 86.56% accuracy, but Low dominates its test hours, so macro F1 = 0.8185 gives useful additional context. Different label tasks should not be ranked by accuracy alone.

The chronological split tests classification in a later period of the same household, not future-hour forecasting or generalization to other homes. Each configuration was run once with a fixed seed; repeated runs, more households and several time-based validation windows would support stronger conclusions. If active power is already available, applying the label rule directly gives the category; the model here demonstrates learning that category from related measurements.

## References

[1] UCI Machine Learning. [Household Electric Power Consumption](https://www.kaggle.com/datasets/uciml/electric-power-consumption-data-set). Kaggle dataset download page used for this project.

[2] Hebrail, G. and Berard, A. (2006). [Individual Household Electric Power Consumption](https://doi.org/10.24432/C58K54). UCI Machine Learning Repository. Dataset license: CC BY 4.0.

[3] LeCun, Y., Bengio, Y. and Hinton, G. (2015). Deep learning. *Nature*, 521, 436-444.

[4] Kingma, D. P. and Ba, J. (2015). Adam: A method for stochastic optimization. *ICLR*.

[5] TensorFlow developers. [Keras Conv1D documentation](https://www.tensorflow.org/api_docs/python/tf/keras/layers/Conv1D).

[6] [Experiment summary](_evaluation/experiment_summary.csv), [parameter comparison](_evaluation/parameter_comparison.csv) and [three-quantile classification report](_evaluation/three_quantiles_report.csv). Local results generated by `CNN_main.py`.

---

Research | Teaching | Innovation
