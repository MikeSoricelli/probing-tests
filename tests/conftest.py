from pathlib import Path

# Tests load configs by relative path, so run them from the repo root.
import os

os.chdir(Path(__file__).resolve().parent.parent)

import pandas as pd

from positional_probe.data import ITEM_COLUMNS


def _one_item(gold):
    row = ["i", "judgebench", "gpt", "g", "Q", "rx", "ry", gold, "test"]
    return pd.DataFrame([row], columns=ITEM_COLUMNS)


ITEMS_X_GOLD = _one_item("X")
ITEMS_Y_GOLD = _one_item("Y")
