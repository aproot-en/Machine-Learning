from pathlib import Path
import sys


## Find the code folder even when running from another directory.
CODE_FOLDER = Path(__file__).resolve().parent / "_code"
sys.path.insert(0, str(CODE_FOLDER))

from main import main


if __name__ == "__main__":
    ## Run data preparation, all KNN experiments, CSV exports and plots.
    main()
