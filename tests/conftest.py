from pathlib import Path

# Tests load configs by relative path, so run them from the repo root.
import os

os.chdir(Path(__file__).resolve().parent.parent)
