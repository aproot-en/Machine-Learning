# k_cluster_run.py
# Run the whole project (all steps) in order:
# load_data -> preprocess -> k_mean -> evaluation -> tune_kmean -> plot_result

import subprocess
import sys

steps = ["load_data.py", "preprocess.py", "k_mean.py", "evaluation.py", "tune_kmean.py", "plot_result.py"]

for step in steps:
    print("\n==========", step, "==========")
    subprocess.run([sys.executable, step], check=True)

print("\nDone! See results/ (csv) and figures/ (png)")
