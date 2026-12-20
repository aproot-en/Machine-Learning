"""Run the whole VGG Cat vs Dog project.

Steps: load images -> split -> fine-tune (depth x learning rate)
-> test the selected model once -> save results and sample predictions.

Usage:
    python main_vgg.py              # rebuild data from _data/
    python main_vgg.py --use-cache  # reuse _output/*.npy
"""
import argparse
import os
import sys
import time

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(BASE_DIR, "_code"))

from fine_tune import (ARCHITECTURES, LEARNING_RATES,  # noqa: E402
                       load_splits, run_fine_tuning)
from paths import EVAL_DIR, PLOT_DIR, RESULT_DIR  # noqa: E402
from test_vgg import test_vgg  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description="VGG Cat vs Dog pipeline")
    parser.add_argument("--use-cache", action="store_true",
                        help="reuse saved train/val/test arrays")
    args = parser.parse_args()

    start = time.time()
    print("--" * 30)
    print("VGG (Deep CNN) Image Recognition: Cat vs Dog")
    print("--" * 30)

    print("\n[Step 1] Loading and splitting dataset...")
    X_train, X_val, X_test, y_train, y_val, y_test, classes = load_splits(
        use_cache=args.use_cache)
    print(f"Classes           : {classes}")
    print(f"Image shape       : {X_train.shape[1:]}")
    print(f"Train / Val / Test: {len(X_train)} / {len(X_val)} / {len(X_test)}")

    n = len(ARCHITECTURES) * len(LEARNING_RATES)
    print(f"\n[Step 2] Fine-tuning {n} candidates: "
          f"{list(ARCHITECTURES)} x lr={LEARNING_RATES}")
    summary = run_fine_tuning(X_train, X_val, X_test,
                              y_train, y_val, y_test, classes)

    print("\n[Step 3] Sample predictions...")
    test_vgg()

    sel = summary["selected"]
    test = summary["test"]
    print("\n" + "--" * 30)
    print(f"Selected model : {sel['architecture']}, "
          f"lr={sel['learning_rate']:g}")
    print(f"Test accuracy  : {test['accuracy'] * 100:.2f}% "
          f"(baseline {summary['baseline_accuracy'] * 100:.2f}%)")
    print(f"Test F1 (macro): {test['f1_macro']:.4f}")
    print(f"Metrics        : {EVAL_DIR}")
    print(f"Figures        : {PLOT_DIR}")
    print(f"Predictions    : {RESULT_DIR}")
    print(f"Total time     : {(time.time() - start) / 60:.1f} min")


if __name__ == "__main__":
    main()
