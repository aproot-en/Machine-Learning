# preprocess.py
# Step 2: Prepare data for clustering
#   2.1 Low-pass filter 40 Hz (remove high frequency noise)
#   2.2 Extract features from each EEG segment
#       - time domain: mean, std, min, max, range, skewness, kurtosis,
#                      line length, zero crossing
#       - frequency domain: band power of delta, theta, alpha, beta, gamma
# Input : results/eeg_raw.csv
# Output: results/eeg_features.csv

import os
import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, welch
from scipy.stats import skew, kurtosis

OUT_DIR = "results"
FS = 173.61        # sampling rate (Hz)
CUTOFF = 40        # low-pass cutoff (Hz)

# EEG frequency bands (Hz)
BANDS = {
    "delta": [0.5, 4],
    "theta": [4, 8],
    "alpha": [8, 13],
    "beta": [13, 30],
    "gamma": [30, 40],
}


def lowpass_filter(signal, cutoff=CUTOFF, fs=FS, order=4):
    # butterworth low-pass filter
    nyq = fs / 2
    b, a = butter(order, cutoff / nyq, btype="low")
    return filtfilt(b, a, signal)


def band_power(signal, fs=FS):
    # power spectral density with Welch method
    freqs, psd = welch(signal, fs=fs, nperseg=256)
    powers = {}
    for name in BANDS:
        low = BANDS[name][0]
        high = BANDS[name][1]
        idx = (freqs >= low) & (freqs < high)
        # area under PSD curve = sum(psd) * frequency step
        powers[name] = np.sum(psd[idx]) * (freqs[1] - freqs[0])
    return powers


def extract_features(signal):
    f = {}
    # time domain
    f["mean"] = np.mean(signal)
    f["std"] = np.std(signal)
    f["min"] = np.min(signal)
    f["max"] = np.max(signal)
    f["range"] = np.max(signal) - np.min(signal)
    f["skewness"] = skew(signal)
    f["kurtosis"] = kurtosis(signal)
    f["line_length"] = np.sum(np.abs(np.diff(signal)))
    f["zero_cross"] = np.sum(np.diff(np.sign(signal - np.mean(signal))) != 0)

    # frequency domain (log scale because power values are very different)
    powers = band_power(signal)
    total = sum(powers.values())
    for name in powers:
        f["log_" + name] = np.log10(powers[name] + 1e-10)
        f["rel_" + name] = powers[name] / total
    return f


if __name__ == "__main__":
    raw = pd.read_csv(os.path.join(OUT_DIR, "eeg_raw.csv"))
    signal_cols = [c for c in raw.columns if c.startswith("x")]
    print("Raw data:", raw.shape)

    feature_rows = []
    for i in range(len(raw)):
        signal = raw.loc[i, signal_cols].values.astype(float)
        signal = lowpass_filter(signal)
        feats = extract_features(signal)
        feats["file"] = raw.loc[i, "file"]
        feats["label"] = raw.loc[i, "label"]
        feature_rows.append(feats)

    features = pd.DataFrame(feature_rows)

    # move file and label to the front
    cols = ["file", "label"] + [c for c in features.columns if c not in ["file", "label"]]
    features = features[cols]

    features.to_csv(os.path.join(OUT_DIR, "eeg_features.csv"), index=False)
    print("Feature table:", features.shape)
    print("Saved ->", os.path.join(OUT_DIR, "eeg_features.csv"))
