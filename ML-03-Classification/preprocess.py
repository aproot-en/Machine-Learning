## =============================================================
## preprocess.py
## Step 3 : Clean data, make features, make class label,
##          and split into train / test set
## Can run alone : python preprocess.py
## =============================================================

import os
import pandas as pd
from sklearn.model_selection import train_test_split

from load_data import load_data, CSV_DIR

## ----- settings -----
TEST_SIZE = 0.2
RANDOM_STATE = 42
CLASS_NAMES = ["Low", "Medium", "High"]

## input features for the model
## NOTE : Global_intensity is NOT used because it is almost the same
##        as Global_active_power (corr = 1.00) -> it would leak the answer
FEATURES = ["Global_reactive_power", "Voltage",
            "Sub_metering_1", "Sub_metering_2", "Sub_metering_3",
            "Hour", "DayOfWeek", "Month", "IsWeekend"]
TARGET = "Power_Level"

TRAIN_FILE = os.path.join(CSV_DIR, "train_data.csv")
TEST_FILE = os.path.join(CSV_DIR, "test_data.csv")


def clean_data(df):
    ## 1) drop rows that have missing values (about 1.25 % of data)
    before = len(df)
    df = df.dropna()
    print("Drop missing rows :", before - len(df))

    ## 2) data is recorded every 1 minute (2 million rows)
    ##    -> change it to hourly average to make it smaller and less noisy
    df = df.resample("h").mean()
    df = df.dropna()   ## hours with no data at all
    print("Hourly data shape :", df.shape)
    return df


def make_features(df):
    ## make time features from the datetime index
    df = df.copy()
    df["Hour"] = df.index.hour
    df["DayOfWeek"] = df.index.dayofweek      ## 0 = Monday, 6 = Sunday
    df["Month"] = df.index.month
    df["IsWeekend"] = (df["DayOfWeek"] >= 5).astype(int)
    return df


def make_label(df):
    ## split Global_active_power into 3 groups with the same size (tertile)
    ## 0 = Low, 1 = Medium, 2 = High
    df = df.copy()
    df[TARGET], bins = pd.qcut(df["Global_active_power"], q=3,
                               labels=[0, 1, 2], retbins=True)
    df[TARGET] = df[TARGET].astype(int)

    print("Class thresholds (kW) :", bins.round(3))
    bin_table = pd.DataFrame({"class": CLASS_NAMES,
                              "min_kW": bins[:-1].round(3),
                              "max_kW": bins[1:].round(3)})
    return df, bin_table


def preprocess(df):
    df = clean_data(df)
    df = make_features(df)
    df, bin_table = make_label(df)

    X = df[FEATURES]
    y = df[TARGET]

    ## stratify = keep the same class ratio in train and test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y)

    return df, X_train, X_test, y_train, y_test, bin_table


def load_train_test():
    ## used by other files : read the saved train / test csv
    ## if not found, run preprocess first
    if not (os.path.exists(TRAIN_FILE) and os.path.exists(TEST_FILE)):
        print("Train/Test file not found -> run preprocess first")
        main()
    train = pd.read_csv(TRAIN_FILE, index_col=0)
    test = pd.read_csv(TEST_FILE, index_col=0)
    X_train, y_train = train[FEATURES], train[TARGET]
    X_test, y_test = test[FEATURES], test[TARGET]
    return X_train, X_test, y_train, y_test


def main():
    os.makedirs(CSV_DIR, exist_ok=True)

    df = load_data()
    df, X_train, X_test, y_train, y_test, bin_table = preprocess(df)

    ## save the result
    df.to_csv(os.path.join(CSV_DIR, "03_hourly_data.csv"))
    bin_table.to_csv(os.path.join(CSV_DIR, "03_class_thresholds.csv"), index=False)
    pd.concat([X_train, y_train], axis=1).to_csv(TRAIN_FILE)
    pd.concat([X_test, y_test], axis=1).to_csv(TEST_FILE)

    ## class count in each set
    count = pd.DataFrame({"train": y_train.value_counts().sort_index(),
                          "test": y_test.value_counts().sort_index()})
    count.index = CLASS_NAMES
    count.to_csv(os.path.join(CSV_DIR, "03_class_count.csv"))

    print("\nTrain size :", X_train.shape)
    print("Test size  :", X_test.shape)
    print("\n--- Class count ---")
    print(count)
    print("\nSaved train_data.csv and test_data.csv in result_csv/")


if __name__ == "__main__":
    main()
