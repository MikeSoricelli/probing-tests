import json

import numpy as np
import pandas as pd
import pytest
import torch

from positional_probe.data import ITEM_COLUMNS
from positional_probe.evaluate import sample_choices, steering_metrics, success_verdict
from positional_probe.metrics import BootResult


def test_sample_choices_other_bucket():
    logits = torch.full((10,), -1e9); logits[3] = 0.; logits[7] = 0.
    c = sample_choices(logits, token_x=3, token_y=5, n=200, temperature=1.0, gen=np.random.default_rng(0))
    assert set(np.unique(c)) == {0, 2} and 70 < (c == 0).sum() < 130


def test_success_verdict_judgebench_ignores_accuracy(cfg):
    v = success_verdict("judgebench",
        steered=dict(pc=.8, mean_abs_p=.5, label_mass=.95), unsteered=dict(pc=.6, mean_abs_p=1.5, label_mass=.97),
        random_best=dict(pc=.61, mean_abs_p=1.4), delta_acc=BootResult(-.05, -.09, -.01, 1000), cfg=cfg)
    assert v["noninferior"] is None and v["success"]


def test_success_verdict_rewardbench_noninferiority(cfg):
    v = success_verdict("rewardbench",
        steered=dict(pc=.9, mean_abs_p=.3, label_mass=.95), unsteered=dict(pc=.7, mean_abs_p=1., label_mass=.96),
        random_best=dict(pc=.7, mean_abs_p=1.), delta_acc=BootResult(-.01, -.03, .01, 1000), cfg=cfg)
    assert v["noninferior"] is False and not v["success"]


def test_steering_metrics_hand_built():
    # Gold X for both items. Item "a" is primacy-inconsistent: run 1 (X first) picks X with d1 = 2,
    # run 2 (Y first) picks Y with d2 = 1, so p = 3. Item "b" picks X in both orders: d1 = 1, d2 = -1, p = 0.
    items = pd.DataFrame([[i, "judgebench", "gpt", f"g{i}", "Q", "rx", "ry", "X", "test"] for i in ("a", "b")],
                         columns=ITEM_COLUMNS)
    rows = pd.DataFrame({"item_id": ["a", "a", "b", "b"], "run": [1, 2, 1, 2],
                         "logit_x": [2.0, 0.0, 1.0, 1.0], "logit_y": [0.0, 1.0, 0.0, 0.0],
                         "label_mass": [0.9, 0.8, 0.7, 0.6]})
    m = steering_metrics(rows, items)
    assert m["pc"] == pytest.approx(0.5)
    assert m["mean_p"] == pytest.approx(1.5) and m["mean_abs_p"] == pytest.approx(1.5)
    assert m["accuracy"] == pytest.approx(0.75)
    assert m["ceiling_accuracy"] == pytest.approx(1.0)
    assert m["label_mass"] == pytest.approx(0.75)
    # a: d1 = 2, d2 = 1 -> |c| = 0.5, (|d1| + |d2|) / 2 = 1.5; b: d1 = 1, d2 = -1 -> |c| = 1, 1.0
    assert m["mean_abs_c"] == pytest.approx(0.75) and m["mean_abs_d"] == pytest.approx(1.25)
    assert set(m) == {"mean_p", "mean_abs_p", "mean_abs_c", "mean_abs_d", "pc", "pf", "pf_cond", "accuracy",
                      "ceiling_accuracy", "label_mass"}


@pytest.mark.network
def test_run_evaluate_end_to_end(tmp_path):
    from positional_probe.config import load_config
    from positional_probe.evaluate import run_evaluate
    from positional_probe.extract import run_extract
    from positional_probe.probe import run_train
    from positional_probe.runs import RunDir
    from positional_probe.sweep import run_steer

    cfg = load_config("configs/tiny_test.yaml", {"output_dir": str(tmp_path)})
    run = RunDir(cfg)
    run_extract(cfg, run)
    run_train(cfg, run)
    gate_path = run.path / "probes" / "gate.json"
    gate = json.loads(gate_path.read_text())
    gate_path.write_text(json.dumps({**gate, "passed": True}))  # exercise the full grid
    run_steer(cfg, run)
    run_evaluate(cfg, run)

    out = run.path / "evaluate"
    rs = json.loads((out / "rs.json").read_text())
    targets = pd.read_parquet(run.path / "targets.parquet")
    for ds, v in rs.items():
        assert set(v) == {"rs", "n"}
        assert v["n"] == 2 * int((~targets.dropped & (targets.dataset == ds)).sum())
        assert 1 / 3 - 1e-9 <= v["rs"] <= 1.0

    sel = json.loads((run.path / "steering" / "selected.json").read_text())
    table = pd.read_parquet(out / "steering_table.parquet")
    assert {"dataset", "direction", "seed", "mode", "condition", "layer", "alpha", "mean_p", "mean_abs_p",
            "mean_abs_c", "mean_abs_d", "pc", "pf", "pf_cond", "accuracy", "ceiling_accuracy", "label_mass", "rs", "n_items"} <= set(table.columns)
    assert len(table) == 2 * len(sel)
    assert set(table.condition) == {"unsteered", "steered"}

    verdicts = json.loads((out / "verdicts.json").read_text())
    assert set(verdicts) == {k for k in sel if k.split("|")[1] != "random"}
    for v in verdicts.values():
        assert {"pc_up", "abs_p_down", "beats_random", "noninferior", "acc_gain", "label_mass_ok", "success",
                "delta_acc", "exploratory"} <= set(v)
        assert set(v["delta_acc"]) == {"mean", "lo", "hi", "n_valid"}
        assert v["exploratory"] is False
    assert run.stage_done("evaluate")
