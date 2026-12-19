import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from prepare_data import FEATURES, ROOT


## Values of C and gamma to try (9 pairs).
C_VALUES = [0.1, 1, 10]
GAMMA_VALUES = [0.01, 0.1, 1]
## Parts of the training data used for the learning curve.
TRAIN_SIZES = [0.1, 0.25, 0.5, 0.75, 1.0]


def make_svm(c, gamma):
    ## Fill missing values, scale the features, then use an RBF SVM.
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         SVC(kernel="rbf", C=c, gamma=gamma, cache_size=1000))


def macro_f1(y_true, y_pred, classes):
    return f1_score(y_true, y_pred, labels=classes, average="macro", zero_division=0)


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
    curve = []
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

        ## Try every C and gamma. Keep the model with the best validation macro F1.
        best_score = -1
        for c in C_VALUES:
            for gamma in GAMMA_VALUES:
                model = make_svm(c, gamma)
                model.fit(train[FEATURES], y_train)
                guess = model.predict(validation[FEATURES])
                score = macro_f1(y_validation, guess, classes)
                tuning.append({"experiment": name, "candidate": f"C={c}, gamma={gamma}",
                               "C": c, "gamma": gamma, "validation_macro_f1": score,
                               "validation_accuracy": accuracy_score(y_validation, guess)})
                if score > best_score:
                    best_score, best_c, best_gamma, best_model = score, c, gamma, model
        best_params = f"C={best_c}, gamma={best_gamma}"

        ## Learning curve: SVM has no epochs, so train the best SVM on more and more rows.
        rng = np.random.default_rng(42)
        order = rng.permutation(len(train))
        for size in TRAIN_SIZES:
            rows = np.sort(order[:int(len(train) * size)])
            X_part = train[FEATURES].iloc[rows]
            y_part = y_train.iloc[rows]
            if size == 1.0:
                model = best_model
            else:
                model = make_svm(best_c, best_gamma)
                model.fit(X_part, y_part)
            train_guess = model.predict(X_part)
            validation_guess = model.predict(validation[FEATURES])
            curve.append({"experiment": name, "train_fraction": size, "train_rows": len(rows),
                          "train_macro_f1": macro_f1(y_part, train_guess, classes),
                          "validation_macro_f1": macro_f1(y_validation, validation_guess, classes),
                          "train_accuracy": accuracy_score(y_part, train_guess),
                          "validation_accuracy": accuracy_score(y_validation, validation_guess)})

        ## Test the selected model once on the later test period.
        guess = best_model.predict(test[FEATURES])
        baseline = DummyClassifier(strategy="most_frequent")
        baseline.fit(train[FEATURES], y_train)
        baseline_guess = baseline.predict(test[FEATURES])
        report = classification_report(y_test, guess, labels=classes, output_dict=True, zero_division=0)
        results.append({
            "experiment": name, "classes": len(classes), "best_params": best_params,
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
        print(f"{name}: {best_params}, test accuracy={accuracy_score(y_test, guess):.4f}", flush=True)

    results = pd.DataFrame(results)
    tuning = pd.DataFrame(tuning)
    distributions = pd.DataFrame(distributions)
    curve = pd.DataFrame(curve)
    results.to_csv(ROOT / "_evaluation" / "experiment_summary.csv", index=False)
    tuning.to_csv(ROOT / "_evaluation" / "parameter_comparison.csv", index=False)
    curve.to_csv(ROOT / "_evaluation" / "learning_curve.csv", index=False)
    pd.DataFrame(thresholds).to_csv(ROOT / "_evaluation" / "label_thresholds.csv", index=False)
    distributions.to_csv(ROOT / "_evaluation" / "class_distribution.csv", index=False)
    predictions.to_csv(ROOT / "_result" / "test_predictions.csv")
    return results, tuning, distributions, matrices, curve
