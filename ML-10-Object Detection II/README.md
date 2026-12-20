# ML-10-Object-Detection-II

BDD100K Road Object Detection is a Python project that fine-tunes a YOLOv8n detector to find 10 kinds of road objects in dashcam images, from cars and pedestrians to traffic lights and signs. The project covers training, evaluation on a held-out test set, detection on random test images and real-time detection from a webcam. Training logs, curves, confusion matrices and annotated images are saved by Ultralytics in `runs/`.

### Dataset and Experiment Setup

| Setting | Value |
| --- | --- |
| Dataset | [BDD100K](https://www.bdd100k.com/): Berkeley DeepDrive driving videos, one keyframe per clip |
| Images | 100,000 dashcam images (1280 x 720), different cities, weather and times of day |
| Format | YOLO labels (`class x_center y_center width height`, normalized), described by `dataset/data.yaml` |
| Classes | 10: person, rider, car, bus, truck, bike, motor, traffic light, traffic sign, train |
| Train / Validation / Test | 70,000 / 10,000 / 20,000 images; 1,288,404 / 185,578 / 367,727 boxes |
| Model | YOLOv8n (3.0 M parameters, 8.1 GFLOPs), starting from COCO-pretrained `yolov8n.pt` |
| Training | 10 epochs, image size 480, batch 8, AMP, optimizer `auto` (SGD, lr0 = 0.01, momentum 0.937, weight decay 0.0005), 3 warm-up epochs, seed 0 |
| Augmentation | Ultralytics defaults (HSV, translate, scale, horizontal flip); `close_mosaic=10` equals the epoch count, so mosaic is off for the whole run |
| Model selection | `best.pt` = epoch with the highest validation fitness (0.1 x mAP50 + 0.9 x mAP50-95); here this is the last epoch |
| Test | `split='test'`, image size 480, confidence 0.001 and IoU 0.7 for NMS (Ultralytics validation defaults) |
| Inference demos | Confidence 0.25; image size 480 for test images, 640 for webcam |
| Metrics | Precision, recall, mAP50, mAP50-95, per-class AP, confusion matrix |
| Hardware | NVIDIA GeForce RTX 4050 Laptop GPU (6 GB), CUDA 12.1, PyTorch 2.5.1, Ultralytics 8.4 |

The classes are very unbalanced. Cars make up 55% of training boxes, traffic signs 19% and traffic lights 14%, while train has only 136 boxes (0.01%) and motor only 3,002.

| Class | Train boxes | Val boxes | Test boxes |
| --- | ---: | ---: | ---: |
| person | 91,435 | 13,265 | 24,650 |
| rider | 4,522 | 649 | 1,294 |
| car | 714,120 | 102,540 | 205,149 |
| bus | 11,688 | 1,597 | 3,217 |
| truck | 30,012 | 4,247 | 8,704 |
| bike | 7,227 | 1,007 | 1,998 |
| motor | 3,002 | 452 | 841 |
| traffic light | 186,301 | 26,891 | 52,840 |
| traffic sign | 239,961 | 34,915 | 69,006 |
| train | 136 | 15 | 28 |

## Project Structure

```text
ML-10-Object-Detection-II/
|-- train.py                   ## Fine-tune YOLOv8n on BDD100K
|-- evaluate.py                ## Test-set precision, recall, mAP50, mAP50-95
|-- image_test.py              ## Detect objects in 5 random test images
|-- realtime_test.py           ## Real-time detection from webcam (press Q to quit)
|-- requirements.txt           ## Python packages
|-- yolov8n.pt                 ## COCO-pretrained starting weights
|-- dataset/
|   |-- data.yaml              ## Dataset path and class names
|   |-- train/  images/ labels/
|   |-- val/    images/ labels/
|   `-- test/   images/ labels/
|-- runs/
|   |-- detect/runs/bdd100k/   ## Training run: weights/best.pt, results.csv, curves, confusion matrix
|   |-- evaluation/            ## Test-set curves and confusion matrix
|   `-- image_test/            ## Annotated test images
`-- README.md
```

### Detection Performance

All scores below use the 20,000-image test set (367,727 boxes). Tables use scores from 0 to 1.

| Split | Precision | Recall | mAP50 | mAP50-95 |
| --- | ---: | ---: | ---: | ---: |
| Validation (epoch 10) | 0.5942 | 0.3224 | 0.3319 | 0.1758 |
| Test | 0.5738 | 0.3227 | 0.3286 | 0.1730 |

Validation and test scores are within 0.5 percentage points of each other, so the model does not depend on the validation set used for model selection.

| Class | Precision | Recall | AP50 | AP50-95 | Test boxes |
| --- | ---: | ---: | ---: | ---: | ---: |
| car | 0.6312 | 0.6316 | **0.6414** | **0.3789** | 205,149 |
| truck | 0.5770 | 0.4234 | 0.4555 | 0.3165 | 8,704 |
| traffic sign | 0.5776 | 0.3963 | 0.4124 | 0.1919 | 69,006 |
| bus | 0.5064 | 0.3827 | 0.3951 | 0.2938 | 3,217 |
| person | 0.5626 | 0.3523 | 0.3804 | 0.1649 | 24,650 |
| traffic light | 0.4990 | 0.4201 | 0.3745 | 0.1202 | 52,840 |
| rider | 0.4573 | 0.2233 | 0.2254 | 0.0994 | 1,294 |
| motor | 0.5601 | 0.1807 | 0.2121 | 0.0877 | 841 |
| bike | 0.3665 | 0.2167 | 0.1894 | 0.0764 | 1,998 |
| train | - | 0.0000 | 0.0000 | 0.0000 | 28 |

Car is the strongest class (AP50 = 0.64), helped by its large share of training boxes and its size in the image. Large vehicles (truck, bus) keep a relatively high AP50-95, which means their boxes are also well placed. Traffic lights reach a similar AP50 to person but a much lower AP50-95 (0.12), because they are small and a few pixels of error change the IoU a lot. Rider, motor and bike are both rare and small, and stay near 0.2 AP50. The model never detects a train: with 136 training boxes it does not learn this class. (Ultralytics reports precision = 1.0 for train only because there are no train predictions, so it is shown as `-`.)

Recall (0.32) is much lower than precision (0.57): most errors are missed objects, not false alarms. The model processes one test image in about 3.7 ms on the RTX 4050 (0.2 ms preprocessing, 2.4 ms inference, 1.0 ms NMS).

<p align="center">
  <img src="runs/evaluation/confusion_matrix_normalized.png"
       alt="Normalized test confusion matrix" width="80%">
  <br>
  <b>Test Confusion Matrix (normalized by true class)</b>
  <br>
  Columns are true classes; the bottom row shows objects the model missed.
</p>

The largest error is missing objects altogether (bottom row): 75% of bikes, 66% of people and 65% of riders and motorcycles are not detected. Confusions between classes follow similar shapes: riders are labeled as person (13%), trucks as car (23%) and buses as car (14%) or truck (12%). In the background column, 58% of false detections are cars, followed by traffic lights (17%) and traffic signs (16%).

<p align="center">
  <img src="runs/evaluation/BoxPR_curve.png"
       alt="Test precision-recall curve" width="80%">
  <br>
  <b>Test Precision-Recall Curve</b>
</p>

### Training Curves

The network is trained for 10 epochs; one epoch takes about 17-21 minutes on the laptop GPU (the first epoch about 37 minutes), and the full run took about 3.3 hours. Box, classification and DFL losses fall for both training and validation every epoch, and validation mAP50 rises from 0.207 to 0.332.

| Epoch | Train box loss | Train cls loss | Val box loss | Val cls loss | Precision | Recall | mAP50 | mAP50-95 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1.7183 | 1.4353 | 1.5824 | 1.0532 | 0.4418 | 0.2298 | 0.2074 | 0.1075 |
| 2 | 1.6644 | 1.0995 | 1.5345 | 0.9503 | 0.4887 | 0.2536 | 0.2402 | 0.1232 |
| 4 | 1.6232 | 1.0060 | 1.4781 | 0.8720 | 0.5167 | 0.2813 | 0.2720 | 0.1419 |
| 6 | 1.5424 | 0.9197 | 1.4351 | 0.8246 | 0.5466 | 0.3092 | 0.3056 | 0.1615 |
| 8 | 1.4972 | 0.8733 | 1.4162 | 0.8040 | 0.5881 | 0.3149 | 0.3230 | 0.1706 |
| 10 | 1.4568 | 0.8306 | 1.4068 | 0.7935 | 0.5942 | 0.3224 | 0.3319 | 0.1758 |

Validation loss is still falling and mAP is still rising at epoch 10, so the model has not converged and shows no sign of overfitting. Training longer, with a larger input size (BDD100K images are 1280 x 720, and many objects are small), or with a larger model such as YOLOv8s should raise the scores further.

![Training and validation curves](runs/detect/runs/bdd100k/results.png)

**Training and validation curves.** Top row: training losses and validation precision and recall; bottom row: validation losses and mAP.

### Detection Examples

`image_test.py` picks 5 random test images, prints each detection with its confidence and saves the annotated image to `runs/image_test/`.

<p align="center">
  <img src="runs/image_test/cfaac5ea-e8a5deb9.jpg"
       alt="Detection example" width="80%">
  <br>
  <b>Detections on a test image (confidence &ge; 0.25)</b>
</p>

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![Ultralytics](https://img.shields.io/badge/Ultralytics_YOLO-111F68?style=for-the-badge&logo=ultralytics&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)
![CUDA](https://img.shields.io/badge/CUDA-76B900?style=for-the-badge&logo=nvidia&logoColor=white)

## Installation on Windows

### 1. Set Up

```powershell
py -3.10 --version
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
```

### 2. Install

All scripts use `device=0`, so an NVIDIA GPU is required. Install PyTorch with CUDA first, then the other packages:

```powershell
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 3. Dataset

Download [BDD100K](https://www.bdd100k.com/) images and detection labels, convert the labels to YOLO format and arrange them as:

```text
dataset/
|-- data.yaml
|-- train/images, train/labels
|-- val/images,   val/labels
`-- test/images,  test/labels
```

`dataset/data.yaml` contains an absolute path. Change `path:` if the project is in another folder.

### 4. Run

```powershell
.\.venv\Scripts\python.exe train.py           # Train (about 3.3 hours on an RTX 4050 Laptop GPU)
.\.venv\Scripts\python.exe evaluate.py        # Test-set metrics
.\.venv\Scripts\python.exe image_test.py      # 5 random test images; any key = next, Q = quit
.\.venv\Scripts\python.exe realtime_test.py   # Webcam; Q = quit
```

Ultralytics saves the training run to `runs/detect/runs/bdd100k/`; the evaluation and demo scripts load `weights/best.pt` from there. Reruns overwrite the same folders (`exist_ok=True`).

## Summary

YOLOv8n, fine-tuned for 10 epochs on BDD100K, reaches a test mAP50 of 0.329 and mAP50-95 of 0.173 over 10 road-object classes, with precision 0.574 and recall 0.323. Car is detected best (AP50 = 0.641), while small and rare classes such as bike, motor and rider stay near 0.2, and train is never detected. Most errors are missed objects rather than false alarms. Validation and test scores agree closely, and the losses were still falling at the last epoch, so longer training, a larger input size than 480 and a larger model are the clearest next steps. Rare classes would also benefit from oversampling or class weighting. The model is small and fast (about 3.7 ms per image on a laptop GPU), which makes it suitable for the real-time webcam demo. The results come from a single training run with seed 0.

## References

[1] Yu, F., Chen, H., Wang, X., Xian, W., Chen, Y., Liu, F., Madhavan, V. and Darrell, T. (2020). [BDD100K: A Diverse Driving Dataset for Heterogeneous Multitask Learning](https://arxiv.org/abs/1805.04687). CVPR 2020. Dataset: [bdd100k.com](https://www.bdd100k.com/), see its license for terms of use.

[2] Jocher, G., Chaurasia, A. and Qiu, J. (2023). [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics). AGPL-3.0 license.

---

Research | Teaching | Innovation
