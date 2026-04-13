from pathlib import Path
import platform
import sys


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent

    print("Project started successfully.")
    print(f"Project root: {project_root}")
    print(f"Python version: {platform.python_version()}")
    print(f"Python executable: {sys.executable}")


if __name__ == "__main__":
    main()