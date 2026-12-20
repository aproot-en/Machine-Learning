"""Project folders, resolved from this file so scripts run from anywhere."""
import os

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_DIR = os.path.join(ROOT_DIR, "_data")              # Cat/ and Dog/ images
OUTPUT_DIR = os.path.join(ROOT_DIR, "_output")          # split arrays + model
EVAL_DIR = os.path.join(ROOT_DIR, "_evaluation")        # metrics and tuning
PLOT_DIR = os.path.join(ROOT_DIR, "_plot_result")       # PNG figures
RESULT_DIR = os.path.join(ROOT_DIR, "_results")         # test predictions

MODEL_PATH = os.path.join(OUTPUT_DIR, "vgg_model.keras")


def make_dirs():
    for folder in (OUTPUT_DIR, EVAL_DIR, PLOT_DIR, RESULT_DIR):
        os.makedirs(folder, exist_ok=True)
