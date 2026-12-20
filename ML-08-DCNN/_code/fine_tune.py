"""Fine-tune VGG hyperparameters: network depth x Adam learning rate.

Every candidate is trained on the same train split, the best one is chosen
by validation accuracy, and only that model is evaluated on the test split.
"""
import csv
import json
import os
import time

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (accuracy_score, confusion_matrix,
                             precision_recall_fscore_support)
from tensorflow import keras

from data_loader import load_data
from evaluate import evaluate_model, plot_history
from split_data import split_dataset
from paths import (DATA_DIR, EVAL_DIR, MODEL_PATH, OUTPUT_DIR, PLOT_DIR,
                   RESULT_DIR, make_dirs)
from vgg_model import VGG16, VGG_SMALL, predict_model, train_model

IMG_SIZE = 50
TEST_SIZE = 0.2
VAL_SIZE = 0.2
MAX_PER_CLASS = 3000
EPOCHS = 30
BATCH_SIZE = 64
SEED = 42

ARCHITECTURES = {"VGG_SMALL": VGG_SMALL, "VGG16": VGG16}
LEARNING_RATES = [1e-4, 5e-4, 1e-3]


def load_splits(use_cache=True):
    """Load images and split them; reuse saved arrays when use_cache=True."""
    names = ["X_train", "X_val", "X_test", "y_train", "y_val", "y_test"]
    paths = [os.path.join(OUTPUT_DIR, f"{n}.npy") for n in names]
    classes_path = os.path.join(OUTPUT_DIR, "classes.json")

    if use_cache and all(os.path.exists(p) for p in paths + [classes_path]):
        print("Using cached splits from _output/")
        arrays = [np.load(p) for p in paths]
        with open(classes_path) as f:
            classes = json.load(f)
        return (*arrays, classes)

    images, labels, classes = load_data(DATA_DIR, IMG_SIZE, MAX_PER_CLASS)
    arrays = split_dataset(images, labels, TEST_SIZE, VAL_SIZE)
    make_dirs()
    for p, a in zip(paths, arrays):
        np.save(p, a)
    with open(classes_path, "w") as f:
        json.dump(classes, f)
    return (*arrays, classes)


def scores(y_true, y_pred):
    p, r, f, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0)
    return {"accuracy": accuracy_score(y_true, y_pred),
            "precision": p, "recall": r, "f1_macro": f}


def plot_curves(histories, metric, save_path):
    fig, axes = plt.subplots(1, len(ARCHITECTURES), figsize=(12, 4.2),
                             sharey=True)
    for ax, arch in zip(axes, ARCHITECTURES):
        for i, lr in enumerate(LEARNING_RATES):
            h = histories[(arch, lr)]
            color = f"C{i}"
            epochs = np.arange(1, len(h[metric]) + 1)
            ax.plot(epochs, h[f"val_{metric}"], color=color,
                    label=f"lr={lr:g} validation")
            ax.plot(epochs, h[metric], color=color, linestyle="--",
                    alpha=0.6, label=f"lr={lr:g} train")
        ax.set_title(arch)
        ax.set_xlabel("Epoch")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel(metric.capitalize())
    axes[-1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"Saved: {save_path}")


def save_test_predictions(model, X_test, y_test, classes, save_path):
    """One row per test image: true class, predicted class and confidence."""
    prob = model.predict(X_test, verbose=0)
    if prob.shape[-1] == 1:
        prob = prob.ravel()
        pred = (prob > 0.5).astype(int)
        conf = np.where(pred == 1, prob, 1 - prob)
        prob_col = f"prob_{classes[1]}"
    else:
        pred = prob.argmax(axis=1)
        conf = prob.max(axis=1)
        prob = conf
        prob_col = "prob_predicted"

    with open(save_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["test_index", "true", "predicted", prob_col,
                         "confidence", "correct"])
        for i in range(len(y_test)):
            writer.writerow([i, classes[y_test[i]], classes[pred[i]],
                             f"{prob[i]:.4f}", f"{conf[i]:.4f}",
                             int(pred[i] == y_test[i])])
    print(f"Saved: {save_path}")


def run_fine_tuning(X_train, X_val, X_test, y_train, y_val, y_test, classes):
    make_dirs()
    print(f"Train / Val / Test: {len(X_train)} / {len(X_val)} / {len(X_test)}")

    rows, histories, models = [], {}, {}

    for arch, blocks in ARCHITECTURES.items():
        for lr in LEARNING_RATES:
            print(f"\n=== {arch}, lr={lr:g} ===")
            keras.utils.set_random_seed(SEED)
            start = time.time()
            model, history = train_model(
                X_train, y_train, X_val, y_val, len(classes),
                epochs=EPOCHS, batch_size=BATCH_SIZE, blocks=blocks,
                learning_rate=lr, verbose=2)
            minutes = (time.time() - start) / 60

            h = history.history
            best_epoch = int(np.argmin(h["val_loss"])) + 1
            val = scores(y_val, predict_model(model, X_val))
            row = {"architecture": arch, "learning_rate": lr,
                   "params": model.count_params(),
                   "best_epoch": best_epoch, "trained_epochs": len(h["loss"]),
                   "val_loss": min(h["val_loss"]),
                   "val_accuracy": val["accuracy"],
                   "val_f1_macro": val["f1_macro"],
                   "minutes": minutes}
            print(row)
            rows.append(row)
            histories[(arch, lr)] = {k: [float(v) for v in vs]
                                     for k, vs in h.items()}
            models[(arch, lr)] = (model, history)

    # Select on validation only; ties keep the smaller val loss
    best = max(rows, key=lambda r: (round(r["val_accuracy"], 4),
                                    -r["val_loss"]))
    key = (best["architecture"], best["learning_rate"])
    model, history = models[key]
    print(f"\nSelected: {key}")

    with open(os.path.join(EVAL_DIR, "tuning_results.csv"), "w",
              newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with open(os.path.join(EVAL_DIR, "tuning_histories.json"), "w") as f:
        json.dump({f"{a}_lr{lr:g}": h for (a, lr), h in histories.items()}, f)

    # Test the selected model once
    predictions = predict_model(model, X_test)
    test = scores(y_test, predictions)
    evaluate_model(y_test, predictions, classes,
                   save_path=os.path.join(PLOT_DIR, "confusion_matrix.png"))
    plot_history(history, os.path.join(PLOT_DIR, "training_history.png"))
    save_test_predictions(model, X_test, y_test, classes,
                          os.path.join(RESULT_DIR, "test_predictions.csv"))

    p, r, f1, support = precision_recall_fscore_support(
        y_test, predictions, labels=list(range(len(classes))),
        zero_division=0)
    baseline = float(np.mean(y_test == np.bincount(y_train).argmax()))
    summary = {"selected": {"architecture": key[0], "learning_rate": key[1]},
               "test": test, "baseline_accuracy": baseline,
               "per_class": {c: {"precision": p[i], "recall": r[i],
                                 "f1": f1[i], "support": int(support[i])}
                             for i, c in enumerate(classes)},
               "confusion_matrix": confusion_matrix(
                   y_test, predictions).tolist()}
    with open(os.path.join(EVAL_DIR, "test_results.json"), "w") as f:
        json.dump(summary, f, indent=2, default=float)
    print(json.dumps(summary, indent=2, default=float))

    plot_curves(histories, "loss", os.path.join(PLOT_DIR,
                                                "learning_curves_loss.png"))
    plot_curves(histories, "accuracy", os.path.join(
        PLOT_DIR, "learning_curves_accuracy.png"))

    # Selected model becomes the one test_vgg.py loads
    model.save(MODEL_PATH)
    print(f"Saved: {MODEL_PATH}")
    return summary


def main():
    run_fine_tuning(*load_splits())


if __name__ == "__main__":
    main()
