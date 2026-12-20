from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
FEATURES = [
    "Global_reactive_power", "Voltage", "Sub_metering_1", "Sub_metering_2",
    "Sub_metering_3", "hour_sin", "hour_cos", "weekday_sin", "weekday_cos",
]
## Minute measurements used as CNN sequence channels (active power and intensity excluded).
MINUTE_FEATURES = ["Global_reactive_power", "Voltage", "Sub_metering_1",
                   "Sub_metering_2", "Sub_metering_3"]


def build_sequences(values, hourly):
    ## Make a 60 x 5 table (minutes x measurements) for every kept hour.
    ## Minutes without data stay NaN and are filled later in train_cnn.py.
    sequences = np.full((len(hourly), 60, 5), np.nan, dtype=np.float32)
    ## Row number of the hour for each minute (-1 if that hour was removed).
    hour_row = hourly.index.get_indexer(values.index.floor("h"))
    keep = hour_row >= 0
    minute = values.index.minute[keep]
    sequences[hour_row[keep], minute] = values.loc[keep, MINUTE_FEATURES].to_numpy(np.float32)
    return sequences


def prepare_data():
    ## Read minute measurements. A question mark means a missing value.
    path = ROOT / "_data" / "household_power_consumption.txt"
    data = pd.read_csv(path, sep=";", na_values=["?", ""], low_memory=False)
    raw_rows = len(data)
    dates = pd.to_datetime(data["Date"] + " " + data["Time"],
                           format="%d/%m/%Y %H:%M:%S", errors="coerce")
    values = data.drop(columns=["Date", "Time"]).apply(pd.to_numeric, errors="coerce")
    values.isna().sum().rename("missing_rows").to_csv(ROOT / "_evaluation" / "missing_values.csv")
    values.index = dates
    invalid_dates = int(values.index.isna().sum())
    values = values.loc[values.index.notna()].sort_index()
    duplicates = int(values.index.duplicated().sum())
    values = values.loc[~values.index.duplicated(keep="first")]

    ## Keep hours with at least 45 observed active-power measurements.
    hourly = values.resample("h").mean()
    hourly["valid_minutes"] = values["Global_active_power"].resample("h").count()
    total_hours = len(hourly)
    hourly = hourly.loc[hourly["valid_minutes"] >= 45].copy()
    hourly.index.name = "timestamp"
    hourly["hour_sin"] = np.sin(2 * np.pi * hourly.index.hour / 24)
    hourly["hour_cos"] = np.cos(2 * np.pi * hourly.index.hour / 24)
    hourly["weekday_sin"] = np.sin(2 * np.pi * hourly.index.dayofweek / 7)
    hourly["weekday_cos"] = np.cos(2 * np.pi * hourly.index.dayofweek / 7)

    ## Split by time before calculating any label thresholds or scaling.
    train_end = int(len(hourly) * 0.6)
    validation_end = int(len(hourly) * 0.8)
    hourly["split"] = "test"
    hourly.iloc[:train_end, hourly.columns.get_loc("split")] = "train"
    hourly.iloc[train_end:validation_end, hourly.columns.get_loc("split")] = "validation"
    hourly.to_csv(ROOT / "_result" / "hourly_data.csv")
    quality = {
        "raw_rows": raw_rows, "invalid_timestamps": invalid_dates,
        "duplicate_timestamps": duplicates, "total_hours": total_hours,
        "excluded_hours": total_hours - len(hourly), "retained_hours": len(hourly),
    }
    pd.Series(quality, name="value").to_csv(ROOT / "_evaluation" / "data_quality.csv")
    sequences = build_sequences(values, hourly)
    splits = hourly.groupby("split").apply(
        lambda part: pd.Series({"rows": len(part), "start": part.index.min(),
                                "end": part.index.max()}), include_groups=False)
    splits.to_csv(ROOT / "_evaluation" / "data_splits.csv")
    return hourly, sequences
