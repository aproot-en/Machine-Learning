## =============================================================
## plot_data.py
## Step 2 : Plot graphs to understand the data (EDA)
## Can run alone : python plot_data.py
## =============================================================

import os
import matplotlib
matplotlib.use("Agg")   ## save image only, do not open a window
import matplotlib.pyplot as plt
import seaborn as sns

from load_data import load_data, BASE_DIR
from preprocess import clean_data, make_features, make_label, CLASS_NAMES

PLOT_DIR = os.path.join(BASE_DIR, "result_plot")


def save_fig(name):
    path = os.path.join(PLOT_DIR, name)
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()
    print("Saved :", path)


def plot_histogram(df):
    ## distribution of each numeric column
    df.hist(bins=50, figsize=(14, 9), color="steelblue", edgecolor="black")
    plt.suptitle("Histogram of each feature (1-minute data)")
    save_fig("02_histogram.png")


def plot_correlation(df):
    ## correlation between columns
    plt.figure(figsize=(9, 7))
    sns.heatmap(df.corr(), annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1)
    plt.title("Correlation heatmap")
    save_fig("02_correlation.png")


def plot_daily_power(df):
    ## daily average of Global_active_power over all years
    daily = df["Global_active_power"].resample("D").mean()
    plt.figure(figsize=(14, 4))
    plt.plot(daily.index, daily.values, linewidth=0.8)
    plt.title("Daily average Global Active Power")
    plt.xlabel("Date")
    plt.ylabel("kW")
    save_fig("02_daily_power.png")


def plot_hour_profile(hourly):
    ## average power for each hour of day (weekday vs weekend)
    profile = hourly.groupby(["Hour", "IsWeekend"])["Global_active_power"].mean().unstack()
    profile.columns = ["Weekday", "Weekend"]
    profile.plot(figsize=(9, 4), marker="o")
    plt.title("Average power by hour of day")
    plt.xlabel("Hour")
    plt.ylabel("kW")
    plt.grid(alpha=0.3)
    save_fig("02_hour_profile.png")


def plot_month_profile(hourly):
    ## average power for each month
    month = hourly.groupby("Month")["Global_active_power"].mean()
    plt.figure(figsize=(9, 4))
    plt.bar(month.index, month.values, color="darkorange")
    plt.title("Average power by month")
    plt.xlabel("Month")
    plt.ylabel("kW")
    plt.xticks(range(1, 13))
    save_fig("02_month_profile.png")


def plot_class_distribution(hourly):
    ## how many samples in each class (Low / Medium / High)
    count = hourly["Power_Level"].value_counts().sort_index()
    plt.figure(figsize=(6, 4))
    plt.bar(CLASS_NAMES, count.values, color=["green", "gold", "red"])
    plt.title("Class distribution (hourly data)")
    plt.ylabel("Count")
    save_fig("02_class_distribution.png")


def plot_boxplot_by_class(hourly):
    ## look at each feature for each class
    cols = ["Global_reactive_power", "Voltage",
            "Sub_metering_1", "Sub_metering_2", "Sub_metering_3", "Hour"]
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    for ax, col in zip(axes.flatten(), cols):
        sns.boxplot(x="Power_Level", y=col, data=hourly, ax=ax)
        ax.set_xticks([0, 1, 2])
        ax.set_xticklabels(CLASS_NAMES)
        ax.set_title(col)
    plt.suptitle("Features by class")
    save_fig("02_boxplot_by_class.png")


def main():
    os.makedirs(PLOT_DIR, exist_ok=True)

    df = load_data()

    ## plots from raw (1-minute) data
    plot_histogram(df)
    plot_correlation(df)
    plot_daily_power(df)

    ## plots from hourly data with class label
    hourly = clean_data(df)
    hourly = make_features(hourly)
    hourly, _ = make_label(hourly)
    plot_hour_profile(hourly)
    plot_month_profile(hourly)
    plot_class_distribution(hourly)
    plot_boxplot_by_class(hourly)


if __name__ == "__main__":
    main()
