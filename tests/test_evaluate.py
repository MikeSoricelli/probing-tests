import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from positional_probe.evaluate import (BASELINE_ID, run_evaluate, sampled_check, steering_metrics,
                                       success_verdict, vllm_hf_agreement)
from positional_probe.metrics import BootResult, repetition_stability
from positional_probe.runs import RunDir


def _items(ids, gold="X"):
    return pd.DataFrame({"item_id": ids, "gold": gold})


def _targets(ids, c, c_gold=None):
    c = np.asarray(c, float)
    return pd.DataFrame({"item_id": ids, "c": c, "c_gold": c if c_gold is None else c_gold, "dropped": False,
                         "y1": False, "y2": False})


def _rows(ids, d1, d2, mass=0.95, tokens=100, hit=False):
    """(item, run) rows from per-run d: run 1 shows X first (d = x - y), run 2 shows Y first (d = y - x)."""
    out = []
    for i, a, b in zip(ids, d1, d2):
        out += [(i, 1, a, 0.0), (i, 2, 0.0, b)]
    df = pd.DataFrame(out, columns=["item_id", "run", "logit_x", "logit_y"])
    df["label_mass"], df["reasoning_tokens"], df["hit_limit"], df["written_agrees"] = mass, tokens, hit, True
    return df


def test_positive_rate_uses_unsteered_reference():
    # Unsteered c > 0 (reference X). The steered readout picks Y in both orders (d1 = -3, d2 = 3):
    # its own c would be negative and give 0 positives, but against the unsteered reference both runs are positive.
    m = steering_metrics(_rows(["a"], [-3.0], [3.0]), _targets(["a"], [1.0]), _items(["a"]))
    assert m["positive_rate"] == 1.0
    assert m["pc"] == 1.0 and m["accuracy"] == 0.0 and m["ceiling_accuracy"] == 1.0


def test_steering_metrics_hand_built():
    ids = ["a", "b", "c"]
    # a: primacy-inconsistent (d1 = 2, d2 = 1); b: picks X both orders; c has no gold.
    rows = _rows(ids, [2.0, 1.0, 1.0], [1.0, -1.0, -1.0], mass=[0.9] * 6, tokens=[10, 10, 20, 20, 30, 30])
    rows.loc[rows.item_id == "c", "hit_limit"] = True
    items = pd.DataFrame({"item_id": ids, "gold": ["X", "X", None]})
    m = steering_metrics(rows, _targets(ids, [0.5, 1.0, 1.0], c_gold=[0.5, 1.0, np.nan]), items)
    assert m["n_pairs"] == 3 and m["pc"] == pytest.approx(2 / 3)
    assert m["positive_rate"] == pytest.approx((0.5 + 0 + 0) / 3)
    assert m["accuracy"] == pytest.approx(0.75) and m["ceiling_accuracy"] == 1.0
    assert m["mean_reasoning_tokens"] == pytest.approx(20) and m["hit_limit_rate"] == pytest.approx(1 / 3)
    assert m["pf"] < 0  # a is d1 > 0, d2 > 0: the first slot won both orders, i.e. primacy (PF > 0 = recency)


def _boot(lo, hi):
    return BootResult((lo + hi) / 2, lo, hi, 100)


def _good():
    steered = dict(label_mass=0.95, mean_reasoning_tokens=100.0, hit_limit_rate=0.0)
    unsteered = dict(label_mass=0.95, mean_reasoning_tokens=100.0, hit_limit_rate=0.0)
    boot = {"vs_unsteered": {"pc": _boot(.1, .3), "positive": _boot(-.3, -.1), "accuracy": _boot(-.01, .02)},
            "vs_random": {"pc": _boot(.05, .2), "positive": _boot(-.2, -.05)}}
    return steered, unsteered, dict(unsteered), boot


def test_success_all_true(cfg):
    st, un, rnd, boot = _good()
    v = success_verdict(st, un, rnd, boot, cfg)
    assert v["success"] and all(v[k] for k in ("pc_up", "positive_down", "beats_random_pc", "beats_random_pos",
                                               "noninferior", "label_mass_ok", "reasoning_ok"))


@pytest.mark.parametrize("flag, tweak", [
    ("pc_up", lambda st, un, b: b["vs_unsteered"].update(pc=_boot(-.05, .3))),
    ("positive_down", lambda st, un, b: b["vs_unsteered"].update(positive=_boot(-.3, .02))),
    ("beats_random_pc", lambda st, un, b: b["vs_random"].update(pc=_boot(-.01, .2))),
    ("beats_random_pos", lambda st, un, b: b["vs_random"].update(positive=_boot(-.2, .01))),
    ("noninferior", lambda st, un, b: b["vs_unsteered"].update(accuracy=_boot(-.05, .02))),
    ("label_mass_ok", lambda st, un, b: st.update(label_mass=0.5)),
    ("reasoning_ok", lambda st, un, b: st.update(mean_reasoning_tokens=10.0)),
    ("reasoning_ok", lambda st, un, b: st.update(hit_limit_rate=0.5)),
])
def test_success_requires_all(cfg, flag, tweak):
    st, un, rnd, boot = _good()
    tweak(st, un, boot)
    v = success_verdict(st, un, rnd, boot, cfg)
    assert v[flag] is False and v["success"] is False
    assert sum(1 for k, x in v.items() if k != "success" and x is False) == 1  # only that criterion failed


def test_success_without_random_control_fails(cfg):
    st, un, _, boot = _good()
    v = success_verdict(st, un, None, {"vs_unsteered": boot["vs_unsteered"]}, cfg)
    assert v["success"] is False and not v["beats_random_pc"]


def _sampled(item, run, choices, mass=0.95):
    return [(item, run, f"sampled-{j}", 1.0 if c == "X" else 0.0, 1.0 if c == "Y" else 0.0, mass)
            for j, c in enumerate(choices)]


def _slogits(rows):
    return pd.DataFrame(rows, columns=["item_id", "run", "setting", "logit_x", "logit_y", "label_mass"])


def test_rs_hand_example():
    # choices [[X, X, Y], [X, X, X]] -> (2/3 + 1) / 2
    lg = _slogits(_sampled("a", 1, "XXY") + _sampled("a", 2, "XXX"))
    out = sampled_check(lg, _targets(["a"], [1.0]), 0.9)
    assert out["rs"] == pytest.approx((2 / 3 + 1) / 2) == pytest.approx(repetition_stability(np.array([[0, 0, 1], [0, 0, 0]])))
    assert out["k"] == 3 and out["n_rows"] == 2 and out["off_format_rate"] == 0


def test_rs_off_format_is_its_own_choice():
    # sample 2 of run 1 is Y-by-logit but off-format: it is a third category, not Y
    lg = _slogits(_sampled("a", 1, "XYY") + _sampled("a", 2, "XXX"))
    lg.loc[(lg.run == 1) & (lg.setting == "sampled-1"), "label_mass"] = 0.1
    lg.loc[(lg.run == 1) & (lg.setting == "sampled-2"), "label_mass"] = 0.1
    out = sampled_check(lg, _targets(["a"], [1.0]), 0.9)
    assert out["rs"] == pytest.approx((2 / 3 + 1) / 2)  # X, off, off -> top count 2
    assert out["off_format_rate"] == pytest.approx(2 / 6)


def test_majority_flip_share():
    t = _targets(["a", "b", "c"], [1.0, 1.0, 1.0])
    t["y2"] = [True, True, False]  # a, b greedy-positive; c is not
    lg = _slogits(_sampled("a", 1, "XXY") + _sampled("a", 2, "YYY")      # majorities X vs Y: flips
                  + _sampled("b", 1, "XXX") + _sampled("b", 2, "XXY")    # X vs X: consistent
                  + _sampled("c", 1, "XXX") + _sampled("c", 2, "YYY"))   # flips, but not greedy-positive
    out = sampled_check(lg, t, 0.9)
    assert out["majority_flip_share"] == pytest.approx(0.5) and out["n_greedy_positive"] == 2


def test_agreement_only_for_vllm(cfg):
    res = pd.DataFrame({"item_id": ["a", "a", "b", "b"], "run": [1, 2, 1, 2], "setting_id": BASELINE_ID,
                        "logit_x": [1.0, 0.0, 1.0, 0.0], "logit_y": [0.0, 1.0, 0.0, 1.0]})
    lg = pd.DataFrame({"item_id": ["a", "a", "b", "b"], "run": [1, 2, 1, 2], "setting": "unsteered",
                       "logit_x": [1.0, 0.0, 0.0, 0.0], "logit_y": [0.0, 1.0, 1.0, 1.0]})
    assert vllm_hf_agreement(cfg, lg, res) is None
    vcfg = replace(cfg, generate=replace(cfg.generate, engine="vllm"))
    assert vllm_hf_agreement(vcfg, lg, res) == pytest.approx(0.75)


# ---------------------------------------------------------------- stage on a synthetic run folder

def _synthetic_run(cfg, tmp_path, gate_passed=True, infeasible=False):
    cfg = replace(cfg, probe=replace(cfg.probe, n_boot=200))
    run = RunDir(cfg, root=tmp_path)
    pool = [f"p{i}" for i in range(20)]
    test = [f"j{i}" for i in range(8)]
    ids = pool + test
    items = pd.DataFrame({"item_id": ids, "gold": "X"})
    items.to_parquet(run.file("items.parquet"))
    # unsteered greedy: d1 = 2, d2 = 1 (X wins run 1, X wins run 2 only if d2 < 0): c = 0.5, run 2 is positive
    targets = pd.DataFrame({"item_id": ids, "c": 0.5, "c_gold": 0.5, "dropped": False, "y1": False, "y2": True})
    targets.to_parquet(run.file("targets.parquet"))
    lg = [(i, r, "unsteered", x, y, 0.95) for i in ids for r, x, y in ((1, 2.0, 0.0), (2, 0.0, 1.0))]
    for i in pool[:6]:
        flip = i in pool[:3]
        lg += _sampled(i, 1, "XXY") + _sampled(i, 2, "YYY" if flip else "XXY")
    _slogits(lg).to_parquet(run.file("logits.parquet"))

    shapes = {BASELINE_ID: (2.0, 1.0), "slot-0-fixed-L02-a4": (2.0, -1.0), "random-0-fixed-L02-a1": (2.0, 1.0),
              "random-1-fixed-L02-a2": (2.0, 1.0), "detection-0-fixed-L02-a2": (2.0, 1.0)}
    rows = []
    for s, members in (("report_pool", pool), ("report_test", test)):
        for sid, (d1, d2) in shapes.items():
            if sid.startswith("detection") and not gate_passed:
                continue
            parts = sid.split("-")
            for i in members:
                rows += [(i, 1, s, sid, parts[0] if sid != BASELINE_ID else "none", d1, 0.0),
                         (i, 2, s, sid, parts[0] if sid != BASELINE_ID else "none", 0.0, d2)]
    res = pd.DataFrame(rows, columns=["item_id", "run", "set", "setting_id", "direction", "logit_x", "logit_y"])
    res["seed"], res["mode"], res["layer"], res["alpha"] = 0, "fixed", 2, 1.0
    res["label_mass"], res["reasoning_tokens"], res["hit_limit"], res["written_agrees"], res["fallback"] = 0.95, 100, False, True, False
    res.to_parquet(run.file("steering/results.parquet"))

    def sel(sid, layer=2, alpha=1.0):
        return {"layer": layer, "alpha": alpha, "pc": 0.5, "setting_id": sid}
    settings = {"slot|0|fixed": sel("slot-0-fixed-L02-a4", alpha=4.0), "random|0|fixed": sel("random-0-fixed-L02-a1"),
                "random|1|fixed": sel("random-1-fixed-L02-a2", alpha=2.0),
                "detection|0|fixed": None if infeasible else sel("detection-0-fixed-L02-a2", alpha=2.0)}
    if not gate_passed:
        settings.pop("detection|0|fixed")
    run.file("steering/selected.json").write_text(json.dumps({"settings": settings, "best_random": 0}))
    run.file("probes/gate.json").write_text(json.dumps({"passed": gate_passed}))
    return cfg, run


def test_run_evaluate_synthetic(cfg, tmp_path):
    cfg, run = _synthetic_run(cfg, tmp_path)
    run_evaluate(cfg, run)
    table = pd.read_parquet(run.path / "evaluate" / "table.parquet")
    assert set(table.set) == {"report_pool", "report_test"} and len(table) == 2 * 5
    base = table[(table.set == "report_pool") & (table.setting_id == BASELINE_ID)].iloc[0]
    assert base.pc == 0 and base.positive_rate == pytest.approx(0.5) and base.n_pairs == 20
    # strict JSON: the parser rejects NaN/Infinity
    doc = json.loads((run.path / "evaluate" / "verdicts.json").read_text(),
                     parse_constant=lambda c: pytest.fail(f"non-strict constant {c}"))
    assert set(doc["verdicts"]) == {"slot|0|fixed", "detection|0|fixed"}
    slot = doc["verdicts"]["slot|0|fixed"]
    assert slot["pc_up"] and slot["positive_down"] and slot["noninferior"] and slot["label_mass_ok"]
    assert not slot["beats_random_pc"] or slot["delta_vs_random"]["pc"]["lo"] > 0
    assert slot["exploratory"] is False and "report_test" in slot
    det = doc["verdicts"]["detection|0|fixed"]
    assert det["success"] is False and det["pc_up"] is False  # identical to unsteered: zero-width CI at 0
    assert doc["sampled_check"]["majority_flip_share"] == pytest.approx(0.5)  # 6 sampled greedy-positive pairs, 3 flip
    assert doc["sampled_check"]["n_greedy_positive"] == 6 and doc["vllm_hf_agreement"] is None
    assert run.stage_done("evaluate")


def test_infeasible_and_exploratory(cfg, tmp_path):
    cfg, run = _synthetic_run(cfg, tmp_path, gate_passed=False, infeasible=True)
    run_evaluate(cfg, run)
    doc = json.loads((run.path / "evaluate" / "verdicts.json").read_text())
    assert doc["exploratory"] is True and set(doc["verdicts"]) == {"slot|0|fixed"}
    assert doc["verdicts"]["slot|0|fixed"]["exploratory"] is True
    cfg2, run2 = _synthetic_run(cfg, tmp_path / "b", infeasible=True)
    run_evaluate(cfg2, run2)
    inf = json.loads((run2.path / "evaluate" / "verdicts.json").read_text())["verdicts"]["detection|0|fixed"]
    assert inf["success"] is False and inf["reason"] == "infeasible"


def test_cli_registers_evaluate():
    from positional_probe import cli
    from positional_probe.evaluate import run_evaluate as fn
    assert cli.STAGES["evaluate"] is fn and "evaluate" not in cli.SHARDABLE
