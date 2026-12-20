import copy

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, log_loss
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from prepare_data import FEATURES, ROOT


## Learning rates to try. The network size stays the same.
LEARNING_RATES = [0.0001, 0.0005, 0.001, 0.005, 0.01]
MAX_EPOCHS = 100
PATIENCE = 10


def macro_f1(y_true, y_pred, classes):
    return f1_score(y_true, y_pred, labels=classes, average="macro", zero_division=0)


def train_mlp(learning_rate, X, y):
    ## Fill missing values and scale with the training data only.
    prep = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    X = prep.fit_transform(X)

    ## The last 10% of the training period is a holdout for early stopping.
    cut = int(len(X) * 0.9)
    X_fit, y_fit = X[:cut], y[:cut]
    X_hold, y_hold = X[cut:], y[cut:]
    all_classes = np.unique(y)

    mlp = MLPClassifier(hidden_layer_sizes=(64, 32), activation="relu", solver="adam",
                        alpha=0.0001, batch_size=256, learning_rate_init=learning_rate,
                        shuffle=True, random_state=42)
    history = []
    best_loss = np.inf
    best_epoch = 0
    wait = 0
    for epoch in range(1, MAX_EPOCHS + 1):
        ## One partial_fit call = one epoch.
        mlp.partial_fit(X_fit, y_fit, classes=all_classes)

        ## Record the learning curve (loss without the L2 penalty).
        fit_prob = mlp.predict_proba(X_fit)
        hold_prob = mlp.predict_proba(X_hold)
        hold_loss = log_loss(y_hold, hold_prob, labels=all_classes)
        history.append({"epoch": epoch,
                        "train_loss": log_loss(y_fit, fit_prob, labels=all_classes),
                        "holdout_loss": hold_loss,
                        "train_accuracy": accuracy_score(y_fit, fit_prob.argmax(axis=1)),
                        "holdout_accuracy": accuracy_score(y_hold, hold_prob.argmax(axis=1))})

        ## Early stopping: keep a copy of the best epoch.
        if hold_loss < best_loss:
            best_loss = hold_loss
            best_epoch = epoch
            best_mlp = copy.deepcopy(mlp)
            wait = 0
        else:
            wait += 1
            if wait >= PATIENCE:
                break
    return prep, best_mlp, history, best_epoch


def run_experiments(hourly):
    train = hourly.loc[hourly["split"] == "train"]
    validation = hourly.loc[hourly["split"] == "validation"]
    test = hourly.loc[hourly["split"] == "test"]
    power = train["Global_active_power"]
    experiments = {
        "binary_median": (["Low", "High"], power.quantile([0.5]).tolist()),
        "three_quantiles": (["Low", "Medium", "High"], power.quantile([1/3, 2/3]).tolist()),
        "four_quantiles": (["Very Low", "Low", "High", "Very High"],
                           power.quantile([0.25, 0.5, 0.75]).tolist()),
        "three_fixed": (["Low", "Medium", "High"], [1.0, 2.0]),
    }
    results = []
    tuning = []
    thresholds = []
    distributions = []
    history_rows = []
    predictions = pd.DataFrame(index=test.index)
    predictions["active_power_kw"] = test["Global_active_power"]
    matrices = {}

    for name, (classes, cuts) in experiments.items():
        ## Thresholds stay fixed after training. The upper interval includes its boundary.
        labels = pd.cut(hourly["Global_active_power"], [-np.inf] + cuts + [np.inf],
                        labels=classes, right=False).astype(str)
        y_train = labels.loc[train.index]
        y_validation = labels.loc[validation.index]
        y_test = labels.loc[test.index]
        for i, cut in enumerate(cuts):
            thresholds.append({"experiment": name, "boundary": i + 1, "power_kw": cut})
        for split in ["train", "validation", "test"]:
            counts = labels.loc[hourly["split"] == split].value_counts()
            for label in classes:
                distributions.append({"experiment": name, "split": split,
                                      "class": label, "count": counts.get(label, 0)})

        ## The network needs class numbers: 0, 1, 2, ...
        y_train_number = np.array([classes.index(label) for label in y_train])

        ## Try every learning rate. Keep the model with the best validation macro F1.
        best_score = -1
        for lr in LEARNING_RATES:
            prep, mlp, history, best_epoch = train_mlp(lr, train[FEATURES], y_train_number)
            for row in history:
                history_rows.append({"experiment": name, "candidate": f"lr={lr:g}",
                                     "learning_rate": lr, **row, "best_epoch": best_epoch})
            number = mlp.predict(prep.transform(validation[FEATURES]))
            guess = np.array([classes[i] for i in number])
            score = macro_f1(y_validation, guess, classes)
            tuning.append({"experiment": name, "candidate": f"lr={lr:g}", "learning_rate": lr,
                           "epochs_trained": len(history), "best_epoch": best_epoch,
                           "validation_macro_f1": score,
                           "validation_accuracy": accuracy_score(y_validation, guess)})
            if score > best_score:
                best_score, best_lr, best_prep, best_mlp = score, lr, prep, mlp

        ## Test the selected model once on the later test period.
        number = best_mlp.predict(best_prep.transform(test[FEATURES]))
        guess = np.array([classes[i] for i in number])
        baseline = DummyClassifier(strategy="most_frequent")
        baseline.fit(train[FEATURES], y_train)
        baseline_guess = baseline.predict(test[FEATURES])
        report = classification_report(y_test, guess, labels=classes, output_dict=True, zero_division=0)
        results.append({
            "experiment": name, "classes": len(classes), "best_params": f"lr={best_lr:g}",
            "validation_macro_f1": best_score, "test_accuracy": accuracy_score(y_test, guess),
            "test_macro_f1": macro_f1(y_test, guess, classes),
            "test_weighted_f1": f1_score(y_test, guess, labels=classes, average="weighted", zero_division=0),
            "baseline_accuracy": accuracy_score(y_test, baseline_guess),
            "baseline_macro_f1": macro_f1(y_test, baseline_guess, classes),
            "test_macro_precision": report["macro avg"]["precision"],
            "test_macro_recall": report["macro avg"]["recall"],
        })
        pd.DataFrame(report).T.to_csv(ROOT / "_evaluation" / f"{name}_report.csv")
        matrix = confusion_matrix(y_test, guess, labels=classes)
        pd.DataFrame(matrix, index=classes, columns=classes).rename_axis("actual").to_csv(
            ROOT / "_evaluation" / f"{name}_confusion_matrix.csv")
        predictions[f"{name}_actual"] = y_test
        predictions[f"{name}_predicted"] = guess
        matrices[name] = (classes, matrix)
        print(f"{name}: lr={best_lr:g}, test accuracy={accuracy_score(y_test, guess):.4f}", flush=True)

    results = pd.DataFrame(results)
    tuning = pd.DataFrame(tuning)
    distributions = pd.DataFrame(distributions)
    history = pd.DataFrame(history_rows)
    results.to_csv(ROOT / "_evaluation" / "experiment_summary.csv", index=False)
    tuning.to_csv(ROOT / "_evaluation" / "parameter_comparison.csv", index=False)
    history.to_csv(ROOT / "_evaluation" / "training_history.csv", index=False)
    pd.DataFrame(thresholds).to_csv(ROOT / "_evaluation" / "label_thresholds.csv", index=False)
    distributions.to_csv(ROOT / "_evaluation" / "class_distribution.csv", index=False)
    predictions.to_csv(ROOT / "_result" / "test_predictions.csv")
    return results, tuning, distributions, matrices, history
