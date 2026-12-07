# load_data.py
# Step 1: Load raw EEG signals from the Bonn EEG Dataset
# Each .txt file = 1 EEG segment (4097 values, 173.61 Hz, 23.6 sec)
# Output: results/eeg_raw.csv  (1 row = 1 segment)

import os
import numpy as np
import pandas as pd

DATA_DIR = "EEG-Dataset"
OUT_DIR = "results"

# folder name -> set name and description
# Z = Set A, O = Set B, N = Set C, F = Set D, S = Set E
FOLDER_INFO = {
    "Z": ["A", "Healthy - eyes open"],
    "O": ["B", "Healthy - eyes closed"],
    "N": ["C", "Interictal - epileptogenic zone"],
    "F": ["D", "Interictal - opposite hemisphere"],
    "S": ["E", "Ictal - seizure"],
}


def load_one_file(path):
    # read one text file, one number per line
    signal = np.loadtxt(path)
    return signal


def load_all_data():
    rows = []
    for folder in FOLDER_INFO:
        set_name = FOLDER_INFO[folder][0]
        folder_path = os.path.join(DATA_DIR, folder)
        file_list = sorted(os.listdir(folder_path))

        for file_name in file_list:
            if not file_name.lower().endswith(".txt"):
                continue
            signal = load_one_file(os.path.join(folder_path, file_name))
            row = [file_name, folder, set_name] + list(signal)
            rows.append(row)

        print("Loaded folder", folder, "(Set", set_name + ") :", len(file_list), "files")

    # make column names
    n_points = len(rows[0]) - 3
    columns = ["file", "folder", "label"] + ["x" + str(i) for i in range(n_points)]
    df = pd.DataFrame(rows, columns=columns)
    return df


if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)

    df = load_all_data()
    print("Data shape:", df.shape)
    print(df["label"].value_counts().sort_index())

    df.to_csv(os.path.join(OUT_DIR, "eeg_raw.csv"), index=False)
    print("Saved ->", os.path.join(OUT_DIR, "eeg_raw.csv"))
