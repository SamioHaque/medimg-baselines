from pathlib import Path
import platform
import sys

import matplotlib
import numpy as np
import pandas as pd
import sklearn


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent

    print("Environment check passed.")
    print(f"Project root: {project_root}")
    print(f"Python version: {platform.python_version()}")
    print(f"Python executable: {sys.executable}")
    print(f"NumPy version: {np.__version__}")
    print(f"Pandas version: {pd.__version__}")
    print(f"Matplotlib version: {matplotlib.__version__}")
    print(f"scikit-learn version: {sklearn.__version__}")


if __name__ == "__main__":
    main()
    