# ML-08-DNN

VGG Cat vs Dog Classification is a Python project that uses a deep convolutional neural network (DCNN) based on the VGG design to classify cat and dog photos. The network is built from scratch in TensorFlow/Keras and does not use pretrained weights. The project compares two network depths and three Adam learning rates on the same stratified data split. It covers image loading, preprocessing, data splitting, model training, hyperparameter tuning, learning curve analysis and performance evaluation. Results are saved as `.csv` and `.json` files and shown in graphs.

### Dataset and Experiment Setup

| Setting | Value |
| --- | --- |
| Dataset | [Microsoft Cats and Dogs (Kaggle Dogs vs. Cats, PetImages)](https://www.microsoft.com/en-us/download/details.aspx?id=54765) |
| Raw data | 24,998 JPEG photos: 12,499 Cat and 12,499 Dog, with different sizes, poses and backgrounds |
| Input | `_data/Cat/` and `_data/Dog/`; class names are detected from the folder names |
| Subset | The first 3,000 readable images per class, in sorted filename order (6,000 images); damaged files are skipped automatically |
| Preprocessing | Convert BGR to RGB; resize to 50 x 50 with `INTER_AREA`; store as `uint8`; scale to 0-1 inside the model (`Rescaling` layer) |
| Augmentation | RandomFlip (horizontal), RandomRotation 0.1, RandomZoom 0.1; used during training only |
| Train / Validation / Test | Stratified random 60 / 20 / 20; 3,600 / 1,200 / 1,200 images; `random_state=42`; both classes balanced in every split |
| Algorithm | Keras VGG: blocks of Conv3x3 -> BatchNorm (ReLU) followed by MaxPool(2) -> GlobalAveragePooling -> Dense 512 -> Dropout 0.5 -> Dense 256 -> Dropout 0.5 -> Dense 1 sigmoid; binary cross-entropy, Adam, batch 64 |
| Baseline | Predicts the most frequent training class (accuracy 50% because the classes are balanced) |
| Fine-tuning | Architecture = VGG_SMALL, VGG16 x initial learning rate = 0.0001, 0.0005, 0.001; 6 candidates; select by validation accuracy |
| Training loop | Up to 30 epochs; loss and accuracy recorded every epoch; seed 42 for every candidate |
| Callbacks | EarlyStopping (patience 8 on validation loss, best weights restored); ReduceLROnPlateau (halve the learning rate after 4 epochs without improvement, minimum 1e-6) |
| Metrics | Accuracy, macro precision, macro recall, macro F1, per-class metrics and confusion matrix |

The test split is never used for training or selection. It is used once, for the selected model only.

## Project Structure

```text
ML-08-DNN/
|-- main_vgg.py               ## Runs the whole project
|-- _code/
|   |-- paths.py              ## Project folders used by every script
|   |-- data_loader.py        ## Read images from class folders, skip damaged files
|   |-- preprocessing.py      ## BGR -> RGB and resize
|   |-- split_data.py         ## Stratified train / validation / test split
|   |-- vgg_model.py          ## VGG16 / VGG_SMALL layouts, build, train, predict
|   |-- fine_tune.py          ## Train 6 candidates, select, test, learning curves
|   |-- evaluate.py           ## Metrics, confusion matrix (%) and training history plots
|   |-- plot_results.py       ## Redraw all figures from saved results, no training
|   |-- test_vgg.py           ## Predict 4 random test images (2 x 2 grid)
|   `-- main.py               ## Original single-model pipeline (VGG16, lr=0.0001); model in _output/main/
|-- _data/
|   |-- Cat/                  ## Cat images, ignored by Git
|   `-- Dog/                  ## Dog images, ignored by Git
|-- _output/                  ## Split arrays (.npy), classes.json and vgg_model.keras, ignored by Git
|-- _evaluation/              ## tuning_results.csv, tuning_histories.json, test_results.json
|-- _plot_result/             ## Generated PNG figures
|-- _results/                 ## test_predictions.csv: true class, prediction and confidence per test image
|-- requirements.txt          ## Python packages
|-- .gitignore                ## Ignore dataset, arrays, models and environments
`-- README.md
```

### Classification Performance

All test scores use the same 1,200 test images (600 Cat, 600 Dog). Precision and recall are macro averages. All performance scores in tables and graphs are percentages (0-100%).

| Model | Selected parameters | Accuracy (%) | Precision (%) | Recall (%) | F1 macro (%) | Baseline accuracy (%) | Baseline F1 macro (%) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| VGG_SMALL | lr=0.0005 | 78.17 | 78.60 | 78.17 | 78.08 | 50.00 | 33.33 |

| Class | Precision (%) | Recall (%) | F1 (%) | Support |
| --- | ---: | ---: | ---: | ---: |
| Cat | 82.13 | 72.00 | 76.73 | 600 |
| Dog | 75.07 | 84.33 | 79.43 | 600 |

<table>
  <tr>
    <td align="center" width="50%">
      <img src="_plot_result/confusion_matrix.png" alt="Test confusion matrix" width="100%">
    </td>
    <td align="center" width="50%">
      <img src="_plot_result/prediction_sample.png" alt="Sample predictions" width="100%">
    </td>
  </tr>
  <tr>
    <td align="center">
      <b>Test Confusion Matrix (image counts)</b><br>
      The model misclassifies 168 cats as dogs and 94 dogs as cats. Dog recall is 0.84, while Cat recall is 0.72.
    </td>
    <td align="center">
      <b>Sample Predictions on Random Test Images</b><br>
      Green = correct, red = wrong. <code>test_vgg.py</code> draws new images on every run.
    </td>
  </tr>
</table>

### Fine-Tuning VGG Parameters

VGG uses only 3 x 3 convolutions and stacks two or three of them before each pooling step. Two stacked 3 x 3 layers see the same 5 x 5 area as one 5 x 5 layer, but they have fewer weights and an extra ReLU between them. Compared with the original VGG16, this project adds BatchNormalization after every convolution, uses GlobalAveragePooling instead of two Dense(4096) layers (about 120M weights), and uses 50 x 50 images instead of 224 x 224, so it can train from scratch on a CPU.

| Parameter | Values tested or used | Role |
| --- | --- | --- |
| Architecture | VGG_SMALL: 32-64-128-256 filters, 2-2-3-3 convs (10 conv layers, 2.18M parameters); VGG16: 64-128-256-512-512 filters, 2-2-3-3-3 convs (13 conv layers, 15.13M parameters) | Network depth and width |
| Adam learning rate | 0.0001, 0.0005, 0.001 | Initial step size; ReduceLROnPlateau can lower it during training |
| Dropout | 0.5, fixed | Regularization in the dense head |
| Batch size | 64, fixed | Images per weight update |
| Epochs | Up to 30, patience 8 | Early stopping on validation loss; best weights restored |
| Input | 50 x 50 x 3 per image | RGB pixels |
| Selection metric | Validation accuracy | Classes are balanced; ties keep the lower validation loss |

| Candidate | Val accuracy (%) | Val F1 macro (%) | Lowest val loss | Best / trained epochs | Training time |
| --- | ---: | ---: | ---: | ---: | ---: |
| VGG_SMALL, lr=0.0001 | 73.75 | 73.66 | 0.5174 | 12 / 20 | 4.4 min |
| **VGG_SMALL, lr=0.0005** | **81.33** | **81.29** | **0.4234** | 16 / 24 | 5.5 min |
| VGG_SMALL, lr=0.001 | 50.00 | 33.33 | 0.7096 | 1 / 9 | 2.1 min |
| VGG16, lr=0.0001 | 73.17 | 73.17 | 0.5404 | 11 / 19 | 16.0 min |
| VGG16, lr=0.0005 | 76.08 | 76.03 | 0.4889 | 11 / 19 | 16.3 min |
| VGG16, lr=0.001 | 78.50 | 78.49 | 0.4609 | 24 / 30 | 27.3 min |

The table shows validation scores for all 6 candidates; bold marks the selected model. Loss is binary cross-entropy, not a percentage.

- **The deeper network did not win.** VGG_SMALL with lr=0.0005 beats the best VGG16 candidate by 2.8 percentage points of validation accuracy, with 7 times fewer parameters and about one fifth of the training time. With only 3,600 training images at 50 x 50, the extra VGG16 block (where 47% of its parameters sit, on a 3 x 3 feature map) adds capacity the data cannot use.
- **lr=0.0001 is too slow** for both networks: validation accuracy reaches only about 73-74% before early stopping ends training.
- **VGG_SMALL with lr=0.001 failed because of early stopping, not because the learning rate cannot work.** Validation loss was lowest at epoch 1 (0.7096) and then jumped above 1.0 while BatchNorm statistics were still settling. Patience 8 stopped training at epoch 9, and the epoch-1 weights that were restored predict one class for every image (accuracy 50%). Its validation accuracy was still rising at epoch 9 (59.33%), so a longer patience could change this result.
- **VGG16 with lr=0.001 reached the 30-epoch limit** (lowest validation loss at epoch 24). It may still improve with more epochs, so it is not proven worse than the selected model.
- Each candidate was trained once with one seed. Validation has 1,200 images, so one standard error of accuracy is about 1.1 percentage points. The 2.8-point gap between the top two candidates is a moderate preference; repeated seeds would be needed to confirm it.

Test accuracy of the selected model (78.17%) is 3.2 percentage points lower than its validation accuracy (81.33%). Part of this gap is expected: the validation split was used both for early stopping and for picking the best of 6 candidates, so its score is optimistic. The test score is the unbiased estimate.

### Learning Curves

Every epoch records training and validation binary cross-entropy loss and accuracy for every candidate. Keras reports training loss and accuracy as averages over each epoch in training mode (with dropout and augmentation), while the weights are still changing.

![Loss for every candidate](_plot_result/learning_curves_loss.png)

**Loss for every candidate.** Solid lines: validation loss; dashed lines: training loss.

![Accuracy for every candidate](_plot_result/learning_curves_accuracy.png)

**Accuracy for every candidate.** Solid lines: validation accuracy; dashed lines: training accuracy.

For the first 3-5 epochs validation accuracy stays at 50% in every run, even when training accuracy is already above 60%. During this phase the BatchNorm moving averages used at evaluation time do not yet match the training batches, so the model predicts a single class. Larger learning rates show large validation-loss spikes in this phase (up to 1.6 for VGG16 with lr=0.0005). After about epoch 10 the curves settle. Training accuracy keeps rising to about 90% while validation accuracy levels off near 75-81%, which shows the model starting to overfit; early stopping keeps the epoch with the lowest validation loss.

![Training history of the selected model](_plot_result/training_history.png)

**Training history of the selected model** (VGG_SMALL, lr=0.0005).

## Tech Stack

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)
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

Download [Microsoft Cats and Dogs](https://www.microsoft.com/en-us/download/details.aspx?id=54765), unzip it and copy the `Cat` and `Dog` folders from `PetImages` into `_data`:

```text
_data/Cat/0.jpg ...
_data/Dog/0.jpg ...
```

### 4. Run

```powershell
.\.venv\Scripts\python.exe main_vgg.py
```

If your current Python environment already has the dependencies:

```powershell
python main_vgg.py              # load images from _data/ and split again
python main_vgg.py --use-cache  # reuse the split arrays in _output/
python _code/test_vgg.py        # predict 4 new random test images with the saved model
```

The entry point loads and splits the data, trains all 6 candidates, tests the selected model once, saves the model as `_output/vgg_model.keras`, writes metrics to `_evaluation/`, figures to `_plot_result/` and per-image test predictions to `_results/`. Output directories are created automatically; reruns overwrite generated files. Graphs are saved without opening interactive windows. To redraw the figures from the saved results without training again, run `python _code/plot_results.py`. TensorFlow 2.11+ does not use the GPU on native Windows, so training runs on the CPU; the recorded full run took about 72 minutes, mostly for the three VGG16 candidates.

## Summary

The VGG_SMALL network trained from scratch with an initial learning rate of 0.0005 classifies cat and dog photos with 78.17% test accuracy and a macro F1 of 78.08%, well above the 50% majority baseline. Dog reaches the higher F1 (79.43%) and Cat the lower (76.73%), because the model mislabels cats as dogs more often than the reverse. On this small, low-resolution subset the full 13-layer VGG16 did not beat the lighter 10-layer network, while taking about five times longer to train. The search is limited: each candidate ran once with one seed, two runs were cut short by early stopping or the epoch limit, and only 6,000 of the 24,998 images were used at 50 x 50 pixels. More images, larger inputs, longer patience, repeated seeds or a pretrained backbone (transfer learning) would be the next steps to improve and confirm these results.

## References

[1] Simonyan, K. and Zisserman, A. (2015). [Very Deep Convolutional Networks for Large-Scale Image Recognition](https://arxiv.org/abs/1409.1556). ICLR 2015.

[2] Ioffe, S. and Szegedy, C. (2015). [Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift](https://arxiv.org/abs/1502.03167). ICML 2015.

[3] Microsoft Research. [Kaggle Cats and Dogs Dataset](https://www.microsoft.com/en-us/download/details.aspx?id=54765). Microsoft Download Center.

---

Research | Teaching | Innovation
