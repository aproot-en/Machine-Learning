## =============================================================
## fine_tune.py
## Step 5 : Find the best parameters for Decision Tree
##          using GridSearchCV (5-fold cross validation)
## Can run alone : python fine_tune.py
## =============================================================

import os
import joblib
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate

from load_data import CSV_DIR
from preprocess import load_train_test, RANDOM_STATE
from decision_tree import (PLOT_DIR, MODEL_DIR, train_decision_tree,
                           plot_feature_importance, plot_tree_top)

BEST_MODEL_FILE = os.path.join(MODEL_DIR, "dt_best.pkl")

## ----- parameters to search -----
PARAM_GRID = {
    "criterion": ["gini", "entropy"],
    "max_depth": [4, 6, 8, 10, 12, 15, 20, None],
    "min_samples_split": [2, 10, 20, 50],
    "min_samples_leaf": [1, 5, 10, 20],
}
CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)


def grid_search(X_train, y_train):
    ## try every combination in PARAM_GRID (2*8*4*4 = 256 models x 5 folds)
    dt = DecisionTreeClassifier(random_state=RANDOM_STATE)
    grid = GridSearchCV(dt, PARAM_GRID, cv=CV, scoring="accuracy",
                        n_jobs=-1, return_train_score=True, verbose=1)
    grid.fit(X_train, y_train)
    return grid


def depth_curve(X_train, y_train, best_params):
    ## change only max_depth, keep other best parameters
    ## to see underfitting / overfitting
    rows = []
    for d in range(1, 26):
        params = dict(best_params)
        params["max_depth"] = d
        dt = DecisionTreeClassifier(random_state=RANDOM_STATE, **params)
        cv = cross_validate(dt, X_train, y_train, cv=CV,
                            scoring="accuracy", return_train_score=True)
        rows.append({"max_depth": d,
                     "train_accuracy": cv["train_score"].mean(),
                     "val_accuracy": cv["test_score"].mean()})
    return pd.DataFrame(rows)


def plot_depth_curve(curve):
    plt.figure(figsize=(9, 5))
    plt.plot(curve["max_depth"], curve["train_accuracy"], marker="o", label="Train")
    plt.plot(curve["max_depth"], curve["val_accuracy"], marker="o", label="Validation (5-fold)")
    plt.title("Accuracy vs max_depth")
    plt.xlabel("max_depth")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, "05_depth_curve.png"), dpi=120)
    plt.close()


def plot_top_params(cv_result):
    ## show the 15 best parameter sets
    top = cv_result.sort_values("rank_test_score").head(15)
    labels = top["params"].astype(str)
    plt.figure(figsize=(11, 6))
    plt.barh(range(len(top)), top["mean_test_score"], xerr=top["std_test_score"],
             color="slateblue")
    plt.yticks(range(len(top)), labels, fontsize=7)
    plt.gca().invert_yaxis()
    plt.xlim(top["mean_test_score"].min() - 0.02, top["mean_test_score"].max() + 0.01)
    plt.title("Top 15 parameter sets (CV accuracy)")
    plt.xlabel("Mean CV accuracy")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, "05_top_params.png"), dpi=120)
    plt.close()


def main():
    os.makedirs(PLOT_DIR, exist_ok=True)
    os.makedirs(MODEL_DIR, exist_ok=True)

    X_train, X_test, y_train, y_test = load_train_test()

    print("Start grid search ...")
    grid = grid_search(X_train, y_train)

    print("\n--- Best parameters ---")
    print(grid.best_params_)
    print("Best CV accuracy : %.4f" % grid.best_score_)

    ## save all grid search result
    cv_result = pd.DataFrame(grid.cv_results_)
    keep = ["params", "param_criterion", "param_max_depth", "param_min_samples_split",
            "param_min_samples_leaf", "mean_train_score", "mean_test_score",
            "std_test_score", "rank_test_score"]
    cv_result[keep].sort_values("rank_test_score").to_csv(
        os.path.join(CSV_DIR, "05_grid_search_result.csv"), index=False)

    best = dict(grid.best_params_)
    best["best_cv_accuracy"] = round(grid.best_score_, 4)
    pd.DataFrame([best]).to_csv(os.path.join(CSV_DIR, "05_best_params.csv"), index=False)

    plot_top_params(cv_result)

    ## depth curve
    print("\nMake depth curve ...")
    curve = depth_curve(X_train, y_train, grid.best_params_)
    curve.round(4).to_csv(os.path.join(CSV_DIR, "05_depth_curve.csv"), index=False)
    plot_depth_curve(curve)

    ## train final model with the best parameters on all training data
    model = train_decision_tree(X_train, y_train, grid.best_params_)
    imp = plot_feature_importance(model, "05_best_feature_importance.png",
                                  "Feature importance (tuned tree)")
    imp.sort_values(ascending=False).to_csv(
        os.path.join(CSV_DIR, "05_best_feature_importance.csv"), header=["importance"])
    plot_tree_top(model, "05_best_tree.png", "Tuned Decision Tree (top 3 levels)")

    joblib.dump(model, BEST_MODEL_FILE)
    print("\nSaved model to model/dt_best.pkl")


if __name__ == "__main__":
    main()
