## =============================================================
## dt_test.py
## Step 6 : Test the models on the test set (data the model never saw)
##          and compare baseline vs tuned model
## Can run alone : python dt_test.py
## =============================================================

import os
import joblib
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, classification_report,
                             confusion_matrix, ConfusionMatrixDisplay)

from load_data import CSV_DIR
from preprocess import load_train_test, CLASS_NAMES
from decision_tree import PLOT_DIR, BASE_MODEL_FILE
from fine_tune import BEST_MODEL_FILE


def load_model(path, name):
    ## if model file not found, run the script that makes it
    if not os.path.exists(path):
        print(name, "model not found -> train it first")
        if path == BASE_MODEL_FILE:
            import decision_tree
            decision_tree.main()
        else:
            import fine_tune
            fine_tune.main()
    return joblib.load(path)


def test_model(model, X_test, y_test, name):
    y_pred = model.predict(X_test)

    result = {"model": name,
              "accuracy": accuracy_score(y_test, y_pred),
              "precision": precision_score(y_test, y_pred, average="macro"),
              "recall": recall_score(y_test, y_pred, average="macro"),
              "f1": f1_score(y_test, y_pred, average="macro"),
              "depth": model.get_depth(),
              "n_leaves": model.get_n_leaves()}

    print("\n=====", name, "=====")
    print(classification_report(y_test, y_pred, target_names=CLASS_NAMES, digits=4))

    ## save classification report
    report = classification_report(y_test, y_pred, target_names=CLASS_NAMES,
                                   output_dict=True)
    pd.DataFrame(report).T.round(4).to_csv(
        os.path.join(CSV_DIR, "06_report_%s.csv" % name))

    ## save prediction of every test sample
    pred = pd.DataFrame({"actual": y_test.values, "predict": y_pred}, index=y_test.index)
    pred.to_csv(os.path.join(CSV_DIR, "06_prediction_%s.csv" % name))

    ## confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(cm, display_labels=CLASS_NAMES)
    disp.plot(cmap="Blues", values_format="d")
    plt.title("Confusion matrix - %s" % name)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, "06_confusion_matrix_%s.png" % name), dpi=120)
    plt.close()

    return result


def plot_compare(compare):
    ## bar chart to compare baseline and tuned model
    metrics = ["accuracy", "precision", "recall", "f1"]
    ax = compare.set_index("model")[metrics].T.plot(kind="bar", figsize=(8, 5),
                                                     color=["gray", "seagreen"])
    for c in ax.containers:
        ax.bar_label(c, fmt="%.3f", fontsize=8)
    plt.title("Baseline vs Tuned Decision Tree (test set)")
    plt.ylabel("Score")
    plt.ylim(0, 1.05)
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, "06_compare_models.png"), dpi=120)
    plt.close()


def main():
    os.makedirs(PLOT_DIR, exist_ok=True)

    X_train, X_test, y_train, y_test = load_train_test()

    base_model = load_model(BASE_MODEL_FILE, "baseline")
    best_model = load_model(BEST_MODEL_FILE, "tuned")

    results = []
    results.append(test_model(base_model, X_test, y_test, "baseline"))
    results.append(test_model(best_model, X_test, y_test, "tuned"))

    compare = pd.DataFrame(results).round(4)
    compare.to_csv(os.path.join(CSV_DIR, "06_compare_models.csv"), index=False)
    plot_compare(compare)

    print("\n--- Compare models ---")
    print(compare.to_string(index=False))


if __name__ == "__main__":
    main()
