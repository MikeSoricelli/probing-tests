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

import pytest

from positional_probe.prompts import Label

TINY = "hf-internal-testing/tiny-random-LlamaForCausalLM"


@pytest.fixture(scope="session")
def tok():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(TINY)


@pytest.fixture
def tok_or_none():
    return None


@pytest.fixture
def items_df():
    rows = [[f"i{k}", "judgebench", "gpt", f"g{k}", f"Q{k}", f"rx{k}", f"ry{k}", "X" if k % 2 else "Y", "test"]
            for k in range(20)]
    return pd.DataFrame(rows, columns=ITEM_COLUMNS)


@pytest.fixture
def fake_pool():
    words = ["Owl", "Elm", "Fox", "Oak", "Bay", "Ivy", "Fern", "Moss", "Pine", "Wren"]
    return [Label(w, 100 + i, w) for i, w in enumerate(words)]


@pytest.fixture
def item_row(items_df, fake_pool):
    from positional_probe.prompts import assign_labels
    import numpy as np
    return assign_labels(items_df, fake_pool, np.random.default_rng(0)).iloc[0]


def render_fixture(tok, filler):
    """Rendered prompt for a fixed question and labels (Fox/Owl), with `filler` as response X."""
    from positional_probe.prompts import render
    row = pd.Series({"question": "Q", "response_x": filler, "response_y": "ry",
                     "label_x": "Fox", "label_y": "Owl"})
    return render(row, 1, tok, "v1", True)
