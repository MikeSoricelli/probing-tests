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


@pytest.fixture
def two_split_table():
    """JudgeBench-like table: groups g0-g2 appear in both gpt and claude splits, g3-g5 only gpt, g6-g7 only claude."""
    rows = []
    for g, splits in {0: "gc", 1: "gc", 2: "gc", 3: "g", 4: "g", 5: "g", 6: "c", 7: "c"}.items():
        for s in splits:
            for run in (1, 2):
                rows.append({"item_id": f"i{g}{s}", "run": run, "group_key": f"g{g}",
                             "meta_split": "gpt" if s == "g" else "claude"})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- steering selection fixtures

@pytest.fixture
def cfg():
    from positional_probe.config import load_config
    return load_config("configs/tiny_test.yaml")


def _synthetic_steering(dataset, cell, n_folds=5, items_per_fold=10):
    """Results/targets/items where `cell(selection, alpha, i) -> (a, b, mass)` sets each item's logits.

    Gold is X for every item. Run 1 has logit_x=a, run 2 logit_x=b, logit_y=0 in both, so
    p = d1 + d2 = a - b; run 1 is correct when a > 0, run 2 when b > 0. alpha=0 rows are the
    unsteered reference (direction "none"); other alphas belong to mean_diff seed 0 fixed at layer 5.
    """
    from positional_probe.config import load_config
    cfg = load_config("configs/tiny_test.yaml", {"steer.selection_folds": [0, 1], "probe.n_boot": 500})
    item_rows, res = [], []
    for fold in range(n_folds):
        selection = fold in cfg.steer.selection_folds
        for i in range(items_per_fold):
            iid = f"{dataset}-{fold}-{i}"
            item_rows.append([iid, dataset, "gpt", f"g-{iid}", "Q", "rx", "ry", "X", "test"])
            for alpha in (0.0, 1.0, 2.0, 3.0):
                a, b, mass = cell(selection, alpha, i)
                ref = alpha == 0.0
                key = dict(dataset=dataset, fold=fold, item_id=iid,
                           direction="none" if ref else "mean_diff", seed=-1 if ref else 0,
                           mode="none" if ref else "fixed", layer=-1 if ref else 5, alpha=alpha)
                res.append({**key, "run": 1, "logit_x": a, "logit_y": 0.0, "label_mass": mass})
                res.append({**key, "run": 2, "logit_x": b, "logit_y": 0.0, "label_mass": mass})
    items = pd.DataFrame(item_rows, columns=ITEM_COLUMNS)
    res = pd.DataFrame(res)
    from positional_probe.targets import compute_targets
    targets = compute_targets(res[res.direction == "none"], items)
    return res, targets, items, cfg


@pytest.fixture
def synthetic_results():
    """JudgeBench. Selection folds: alpha 0 -> |p|=1; 1 -> 0.5; 2 -> 0 with label_mass 0.1; 3 -> 0.8.
    Reporting folds: alpha 3 -> |p|=0 (would win if reporting folds leaked into selection)."""
    def cell(selection, alpha, i):
        if alpha == 0.0:
            return 1.5, 0.5, 0.9
        if alpha == 1.0:
            return 1.0, 0.5, 0.9
        if alpha == 2.0:
            return 0.5, 0.5, 0.1
        return (1.3, 0.5, 0.9) if selection else (0.5, 0.5, 0.9)

    def make():
        return _synthetic_steering("judgebench", cell)
    return make


@pytest.fixture
def synthetic_results_rb():
    """RewardBench. alpha 0: |p|=1, accuracy 1.0. alpha 1: |p|=0.2 but every 10th item is wrong in
    both runs (-10 pp). alphas 2 and 3: |p| unchanged and label mass collapsed."""
    def cell(selection, alpha, i):
        if alpha == 0.0:
            return 1.5, 0.5, 0.9
        if alpha == 1.0:
            return (-0.1, -0.3, 0.9) if i % 10 == 0 else (0.6, 0.4, 0.9)
        return 1.5, 0.5, 0.1

    def make():
        return _synthetic_steering("rewardbench", cell)
    return make
