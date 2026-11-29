from pathlib import Path

# Tests load configs by relative path, so run them from the repo root.
import os

os.chdir(Path(__file__).resolve().parent.parent)

import pandas as pd

from positional_probe.data import ITEM_COLUMNS


def _one_item(gold):
    row = ["i", "judgebench", "test", "gpt", "g", "Q", "rx", "ry", gold, "test"]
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
    rows = [[f"i{k}", "judgebench", "test", "gpt", f"g{k}", f"Q{k}", f"rx{k}", f"ry{k}", "X" if k % 2 else "Y", "test"]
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
    return render(row, 1, tok, "v2", True)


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


# ---------------------------------------------------------------- report fixtures

def _write_extract_artifacts(root, n=24):
    """items/logits/targets/metadata/extract marker for two datasets (n items each)."""
    import json
    import numpy as np
    from positional_probe.targets import compute_targets

    rng_ = np.random.default_rng(0)
    rows, logit_rows = [], []
    for ds in ("judgebench", "rewardbench"):
        for k in range(n):
            iid = f"{ds}-{k}"
            rows.append([iid, ds, "gpt" if k % 2 else "claude", f"g{ds}{k // 2}", "Q", "rx", "ry",
                         "X" if k % 2 else "Y", "gpt" if k % 2 else "claude"])
            for run in (1, 2):
                logit_rows.append({"item_id": iid, "run": run, "logit_x": float(rng_.normal()),
                                   "logit_y": float(rng_.normal()), "label_mass": 0.95 if ds == "judgebench" else 0.7,
                                   "n_tokens": 50, "drop_reason": None})
    items = pd.DataFrame(rows, columns=ITEM_COLUMNS)
    logits = pd.DataFrame(logit_rows)
    targets = compute_targets(logits, items)
    root.mkdir(parents=True, exist_ok=True)
    (root / "stages").mkdir(exist_ok=True)
    items.to_parquet(root / "items.parquet")
    logits.to_parquet(root / "logits.parquet")
    targets.to_parquet(root / "targets.parquet")
    (root / "metadata.json").write_text(json.dumps({
        "model": "tiny", "quant": None, "dtype": "float32", "gpu": None, "package_version": "0.0",
        "git_commit": "abc", "config_hash": "h", "n_layers": 4, "d_model": 16}))
    (root / "config.yaml").write_text("name: synthetic\n")
    (root / "stages" / "extract.done").write_text("h")
    return items, targets


@pytest.fixture
def partial_run_dir(tmp_path):
    """Run folder with only extract-stage artifacts."""
    root = tmp_path / "partial"
    _write_extract_artifacts(root)
    return root


@pytest.fixture
def synthetic_run_dir(tmp_path):
    """Minimal versions of every artifact the report reads (all stages done, gate passed)."""
    import json
    import numpy as np

    root = tmp_path / "synthetic"
    _, targets = _write_extract_artifacts(root)
    rng_ = np.random.default_rng(1)
    models = ["probe", "avg_probe", "b1", "b2", "shuffled", "length"]
    for ds in ("judgebench", "rewardbench"):
        d = root / "probes" / ds
        d.mkdir(parents=True)
        t = targets[targets.dataset == ds]
        t.assign(row=range(len(t))).to_parquet(d / "table.parquet")
        pd.DataFrame([{"item_id": i, "row": r, "layer": 2, "model": "probe", "pred": 0.0}
                      for r, i in enumerate(t.item_id)]).to_parquet(d / "oof.parquet")
        pd.DataFrame([{"layer": layer, "model": m, "spearman_row": float(rng_.uniform(0, 1)),
                       "spearman_item": float(rng_.uniform(0, 1)), "r2_row": float(rng_.uniform(0, 1)),
                       "r2_item": float(rng_.uniform(0, 1)), "sign_acc": 0.6}
                      for layer in (-1, 0, 1, 2, 3) for m in models]).to_parquet(d / "sweep.parquet")
        pd.DataFrame([{"tertile": k, "abs_c_lo": k * 1.0, "abs_c_hi": k + 1.0, "n_items": 8,
                       "spearman_row": 0.3, "spearman_item": 0.4} for k in range(3)]).to_parquet(d / "tertiles.parquet")
        (d / "flags.json").write_text(json.dumps({"precision": 0.6, "recall": 0.5, "auroc": 0.7}))
    boot = {"mean": 0.2, "lo": 0.05, "hi": 0.35, "n_valid": 2000}
    (root / "probes" / "gate.json").write_text(json.dumps({
        "dataset": "judgebench", "layer": 2, "passed": True, "b1": boot, "b2": boot,
        "report_only": {"rewardbench": {"passed": False, "b1": boot, "b2": {**boot, "lo": -0.1}}}}))
    gen = [{"train": a, "test": b, "model": m, "spearman": 0.3, "r2": 0.1}
           for a, b in (("judgebench", "rewardbench"), ("rewardbench", "judgebench")) for m in ("probe", "b1", "b2")]
    pd.DataFrame(gen).to_parquet(root / "probes" / "generalization.parquet")
    (root / "probes" / "generalization.json").write_text(json.dumps({"skipped": [
        {"train": "judgebench-gpt", "test": "judgebench-claude", "reason": "empty split"}]}))

    (root / "steering").mkdir()
    sel, res, table, verdicts = {}, [], [], {}
    for ds in ("judgebench", "rewardbench"):
        for direction, seed, mode in (("mean_diff", 0, "fixed"), ("random", 1, "fixed")):
            key = f"{ds}|{direction}|{seed}|{mode}"
            sel[key] = {"layer": 2, "alpha": 1.0, "infeasible": False}
            for alpha in (0.0, 0.5, 1.0):
                for item in range(4):
                    for run in (1, 2):
                        res.append({"dataset": ds, "fold": item, "item_id": f"{ds}-{item}", "run": run,
                                    "direction": direction, "seed": seed, "mode": mode, "layer": 2,
                                    "alpha": alpha, "logit_x": (1.0 - alpha * item / 4) if run == 1 else 0.0,
                                    "logit_y": 0.0, "label_mass": 0.9})
            for cond, alpha in (("unsteered", 0.0), ("steered", 1.0)):
                table.append({"dataset": ds, "direction": direction, "seed": seed, "mode": mode,
                              "condition": cond, "layer": 2, "alpha": alpha, "mean_p": 0.1, "mean_abs_p": 1.0 - alpha / 2,
                              "mean_abs_c": 0.7, "mean_abs_d": 1.2 - alpha / 2,
                              "pc": 0.5 + alpha / 4, "pf": 0.1, "pf_cond": 0.2, "accuracy": 0.7,
                              "ceiling_accuracy": 0.8, "label_mass": 0.9, "rs": 0.9, "n_items": 12})
            verdicts[key] = {"pc_up": True, "abs_p_down": True, "beats_random": None, "noninferior": None,
                             "acc_gain": None, "label_mass_ok": True, "success": True, "exploratory": False,
                             "delta_acc": {"mean": 0.0, "lo": -0.01, "hi": 0.01, "n_valid": 2000}}
    (root / "steering" / "selected.json").write_text(json.dumps(sel))
    pd.DataFrame(res).to_parquet(root / "steering" / "results.parquet")
    (root / "evaluate").mkdir()
    pd.DataFrame(table).to_parquet(root / "evaluate" / "steering_table.parquet")
    (root / "evaluate" / "verdicts.json").write_text(json.dumps(verdicts))
    (root / "evaluate" / "rs.json").write_text(json.dumps({"judgebench": {"rs": 0.8, "n": 24},
                                                           "rewardbench": {"rs": 0.9, "n": 24}}))
    for s in ("train", "steer", "evaluate"):
        (root / "stages" / f"{s}.done").write_text("h")
    return root
