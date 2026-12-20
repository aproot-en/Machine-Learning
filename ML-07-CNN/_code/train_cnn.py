import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from prepare_data import FEATURES, ROOT


## Learning rates to try. The CNN structure stays the same.
LEARNING_RATES = [0.0001, 0.0005, 0.001, 0.005, 0.01]
TIME_FEATURES = ["hour_sin", "hour_cos", "weekday_sin", "weekday_cos"]
EPOCHS = 40


def macro_f1(y_true, y_pred, classes):
    return f1_score(y_true, y_pred, labels=classes, average="macro", zero_division=0)


def make_inputs(hourly, sequences, is_train):
    ## 1 if all 5 measurements exist in that minute, otherwise 0.
    observed = (~np.isnan(sequences).any(axis=2, keepdims=True)).astype(np.float32)

    ## Fill missing minutes with the training median of each measurement.
    train_rows = sequences[is_train].reshape(-1, 5)
    medians = np.nanmedian(train_rows, axis=0)
    filled = np.where(np.isnan(sequences), medians, sequences)

    ## Scale each measurement with the training mean and standard deviation.
    train_rows = filled[is_train].reshape(-1, 5)
    scaled = (filled - train_rows.mean(axis=0)) / (train_rows.std(axis=0) + 1e-6)

    ## Repeat the hour and weekday features for all 60 minutes.
    time = hourly[TIME_FEATURES].to_numpy(np.float32)[:, None, :].repeat(60, axis=1)

    ## Final input for each hour: 60 minutes x 10 channels.
    return np.concatenate([scaled, observed, time], axis=2).astype(np.float32)


def make_cnn(learning_rate, n_classes):
    model = tf.keras.Sequential([
        tf.keras.Input(shape=(60, 10)),
        tf.keras.layers.Conv1D(32, 5, padding="same", activation="relu"),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.MaxPooling1D(2),
        tf.keras.layers.Conv1D(64, 5, padding="same", activation="relu"),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.GlobalAveragePooling1D(),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(64, activation="relu"),
        tf.keras.layers.Dense(n_classes, activation="softmax"),
    ])
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


def run_experiments(hourly, sequences):
    is_train = (hourly["split"] == "train").to_numpy()
    is_validation = (hourly["split"] == "validation").to_numpy()
    is_test = (hourly["split"] == "test").to_numpy()
    train = hourly.loc[is_train]
    test = hourly.loc[is_test]
    X = make_inputs(hourly, sequences, is_train)
    X_train, X_validation, X_test = X[is_train], X[is_validation], X[is_test]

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
        y_train = labels[is_train]
        y_validation = labels[is_validation]
        y_test = labels[is_test]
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
            tf.keras.utils.set_random_seed(42)
            model = make_cnn(lr, len(classes))
            ## validation_split=0.1 uses the last 10% of the training period as a holdout.
            stop = tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=8,
                                                    restore_best_weights=True)
            fit = model.fit(X_train, y_train_number, epochs=EPOCHS, batch_size=128,
                            validation_split=0.1, shuffle=True, callbacks=[stop], verbose=0)
            h = fit.history
            best_epoch = int(np.argmin(h["val_loss"])) + 1

            ## Record the learning curve.
            for i in range(len(h["loss"])):
                history_rows.append({"experiment": name, "candidate": f"lr={lr:g}",
                                     "learning_rate": lr, "epoch": i + 1,
                                     "train_loss": h["loss"][i], "holdout_loss": h["val_loss"][i],
                                     "train_accuracy": h["accuracy"][i],
                                     "holdout_accuracy": h["val_accuracy"][i],
                                     "best_epoch": best_epoch})

            number = model.predict(X_validation, verbose=0).argmax(axis=1)
            guess = np.array([classes[i] for i in number])
            score = macro_f1(y_validation, guess, classes)
            tuning.append({"experiment": name, "candidate": f"lr={lr:g}", "learning_rate": lr,
                           "epochs_trained": len(h["loss"]), "best_epoch": best_epoch,
                           "validation_macro_f1": score,
                           "validation_accuracy": accuracy_score(y_validation, guess)})
            print(f"  {name} lr={lr:g}: validation macro F1={score:.4f}", flush=True)
            if score > best_score:
                best_score, best_lr, best_model = score, lr, model

        ## Test the selected model once on the later test period.
        number = best_model.predict(X_test, verbose=0).argmax(axis=1)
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
