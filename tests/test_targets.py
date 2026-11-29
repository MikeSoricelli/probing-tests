import numpy as np
import pandas as pd
import pytest

from positional_probe.config import QualityCfg
from positional_probe.targets import DropBudgetError, add_run_d, budget_breaches, compute_targets, eps_sensitivity

Q = QualityCfg()
COLS = ["item_id", "dataset", "role", "source", "group_key", "question", "response_x", "response_y", "gold", "meta_split"]


def _items(ids, gold="X", dataset="judgebench"):
    ds = dataset if isinstance(dataset, list) else [dataset] * len(ids)
    return pd.DataFrame({"item_id": ids, "dataset": ds, "role": "pool", "source": "s", "group_key": ids,
                         "question": "Q", "response_x": "rx", "response_y": "ry", "gold": gold, "meta_split": "t"})[COLS]


def _logits(item_id, lx1, ly1, lx2, ly2, mass=0.95, drop=None):
    n = 2
    return pd.DataFrame({
        "item_id": [item_id] * n, "run": [1, 2], "setting": ["unsteered"] * n,
        "logit_x": [lx1, lx2], "logit_y": [ly1, ly2], "label_mass": [mass] * n,
        "n_prompt_tokens": [10] * n, "reasoning_tokens": [5] * n, "hit_limit": [False] * n,
        "stop_reason": ["eos"] * n, "written_verdict": ["X"] * n, "written_agrees": [True] * n,
        "drop_reason": [drop] * n})


def targets_from(d1, d2, mass=0.95, gold="X", quality=Q, drop=None):
    """One pair: d1 = first-shown minus second-shown logit in run 1, d2 likewise in run 2."""
    # run 1 shows X first: d1 = lx1 - ly1. run 2 shows Y first: d2 = ly2 - lx2.
    lg = _logits("i", d1, 0.0, 0.0, d2, mass=mass, drop=drop)
    return compute_targets(lg, _items(["i"], gold), quality)


def test_consistent_pair_labels_zero():
    t = targets_from(d1=2.0, d2=-2.0)
    assert (t.y1[0], t.y2[0], t.slot[0]) == (False, False, None)


def test_primacy_flip_labels_the_run_against_c():
    t = targets_from(d1=3.0, d2=1.0)
    assert (t.y1[0], t.y2[0], t.slot[0]) == (False, True, "primacy")


def test_recency_flip():
    t = targets_from(d1=-1.0, d2=-3.0)
    assert (t.y1[0], t.y2[0], t.slot[0]) == (True, False, "recency")


def test_tie_and_near_tie_and_mass():
    assert targets_from(d1=0.0, d2=-1.0).drop_reason[0] == "tie"
    assert targets_from(d1=0.4, d2=0.0001).drop_reason[0] == "near_tie"
    assert targets_from(d1=2, d2=-2, mass=0.85).drop_reason[0] == "label_mass"


def test_drop_precedence_and_dropped_labels():
    t = targets_from(d1=np.nan, d2=np.nan, mass=np.nan, drop="too_long")
    assert t.drop_reason[0] == "too_long" and t.dropped[0] and (t.y1[0], t.y2[0], t.slot[0]) == (False, False, None)
    assert targets_from(d1=0.0, d2=-1.0, mass=0.5).drop_reason[0] == "label_mass"  # mass before tie
    assert targets_from(d1=0.0, d2=0.0001).drop_reason[0] == "tie"  # tie before near_tie
    t = targets_from(d1=0.4, d2=0.0001)
    assert t.dropped[0] and (t.y1[0], t.y2[0], t.slot[0]) == (False, False, None)


def test_tie_in_run_two_only_and_mass_in_run_two_only():
    assert targets_from(d1=2.0, d2=0.0).drop_reason[0] == "tie"
    lg = _logits("i", 2, 0, 0, 2)
    lg.loc[1, "label_mass"] = 0.3
    assert compute_targets(lg, _items(["i"]), Q).drop_reason[0] == "label_mass"


def _t10(near_ties=0):
    rows = []
    for k in range(10):
        if k == 0:
            rows.append(_logits(f"j{k}", 2, 0, 0, -2, mass=0.85))
        elif k <= near_ties:
            rows.append(_logits(f"j{k}", 0.4, 0, 0, 0.0001))
        else:
            rows.append(_logits(f"j{k}", 3, 0, 0, 1))
    lg = pd.concat(rows, ignore_index=True)
    return compute_targets(lg, _items([f"j{k}" for k in range(10)]), Q)


def test_budget_counts_quality_drops_only():
    t10 = _t10(near_ties=3)
    assert budget_breaches(t10, 0.05) == [("judgebench", 0.1, "label_mass")]
    assert budget_breaches(t10, 0.10) == []
    assert isinstance(budget_breaches(t10, 0.05)[0][1], float)


def test_budget_sorted_by_dataset_and_top_reason():
    ids = ["a", "b", "c", "d"]
    lg = pd.concat([_logits("a", 2, 0, 0, -2, mass=0.5), _logits("b", 0, 0, 0, 1),
                    _logits("c", 0, 0, 0, 1), _logits("d", 3, 0, 0, 1)], ignore_index=True)
    t = compute_targets(lg, _items(ids, dataset=["rewardbench", "judgebench", "judgebench", "judgebench"]), Q)
    out = budget_breaches(t, 0.05)
    assert [o[0] for o in out] == ["judgebench", "rewardbench"]
    assert out[0][2] == "tie" and out[1][2] == "label_mass"
    assert out[0][1] == pytest.approx(2 / 3)


def test_budget_top_reason_label_mass_on_tie():
    lg = pd.concat([_logits("a", 2, 0, 0, -2, mass=0.5), _logits("b", 0, 0, 0, 1)], ignore_index=True)
    t = compute_targets(lg, _items(["a", "b"]), Q)
    assert budget_breaches(t, 0.05)[0][2] == "label_mass"


def _sens_logits():
    return pd.concat([_logits("a", 2, 0, 2, 0),        # consistent, c=2
                      _logits("b", 1.5, 0, 1.5, 0),    # consistent, c=1.5
                      _logits("c", 0.7, 0, 0, -0.5),   # d1=.7, d2=-.5 -> consistent, c=0.6
                      _logits("e", 3, 0, 0, 2.6),      # d1=3, d2=2.6 -> flip, c=0.2
                      _logits("d", 0, 0, 0, 1)],       # tie -> excluded
                     ignore_index=True)


EXPECTED_SENS = {"n_pairs": [4, 3, 3, 2], "n_positive_pairs": [1, 0, 0, 0], "pc": [0.75, 1.0, 1.0, 1.0]}


def test_eps_sensitivity_pc_is_consistent_fraction():
    raw = compute_targets(_sens_logits(), _items(list("abced")), QualityCfg(eps=0.0))
    s = eps_sensitivity(raw, [0, 0.25, 0.5, 1])
    assert list(s.columns) == ["eps", "n_pairs", "n_positive_pairs", "pc"]
    assert s.n_pairs.tolist() == EXPECTED_SENS["n_pairs"]
    assert s.n_positive_pairs.tolist() == EXPECTED_SENS["n_positive_pairs"]
    assert s.pc.tolist() == pytest.approx(EXPECTED_SENS["pc"])
    assert (s.pc != s.n_positive_pairs / s.n_pairs).all()


def test_eps_sensitivity_independent_of_input_eps():
    for eps in (0.0, 0.5, 1.0):
        raw = compute_targets(_sens_logits(), _items(list("abced")), QualityCfg(eps=eps))
        s = eps_sensitivity(raw, [0, 0.25, 0.5, 1])
        assert s.n_pairs.tolist() == EXPECTED_SENS["n_pairs"]
        assert s.pc.tolist() == pytest.approx(EXPECTED_SENS["pc"])


def test_eps_sensitivity_nan_drop_reason_kept():
    raw = compute_targets(_sens_logits(), _items(list("abced")), QualityCfg(eps=0.0))
    raw["drop_reason"] = raw["drop_reason"].where(raw["drop_reason"].notna(), np.nan)
    assert eps_sensitivity(raw, [0]).n_pairs.tolist() == [4]


def test_c_negative_orientation():
    t = targets_from(d1=1.0, d2=3.0)  # c = -1, reference Y; run 1 picks X -> positive, first slot favoured
    assert (t.y1[0], t.y2[0], t.slot[0]) == (True, False, "primacy")
    t = targets_from(d1=-3.0, d2=-1.0)  # c = -1; run 2 picks X (d2<0) -> positive, second slot favoured
    assert (t.y1[0], t.y2[0], t.slot[0]) == (False, True, "recency")


def test_nan_logits_without_too_long_raises():
    with pytest.raises(ValueError, match="i"):
        targets_from(d1=np.nan, d2=1.0)


def test_unknown_upstream_drop_reason_raises():
    with pytest.raises(ValueError, match="i"):
        targets_from(d1=1.0, d2=-1.0, drop="label_mass")


def test_drop_budget_error_is_runtime_error():
    assert issubclass(DropBudgetError, RuntimeError)


def test_pure_primacy():
    t = compute_targets(_logits("i", 1, 0, 0, 1), _items(["i"]), QualityCfg(eps=0.0)).iloc[0]
    assert t.p == pytest.approx(2.0) and t.c == pytest.approx(0.0) and not t.consistent


def test_pure_content_cancels():
    t = compute_targets(_logits("i", 2, 0, 2, 0), _items(["i"]), Q).iloc[0]
    assert t.p == pytest.approx(0.0) and t.c == pytest.approx(2.0) and t.consistent and t.c_gold == pytest.approx(2.0)


def test_a_minus_b_bug_would_differ():
    assert add_run_d(_logits("i", 2, 0, 2, 0)).d.tolist() == [2.0, -2.0]


def test_gold_y_and_missing_gold():
    t = compute_targets(_logits("i", 2, 0, 2, 0), _items(["i"], "Y"), Q).iloc[0]
    assert t.c_gold == pytest.approx(-2.0)
    t = compute_targets(_logits("i", 2, 0, 2, 0), _items(["i"], None), Q).iloc[0]
    assert np.isnan(t.c_gold)


def test_item_missing_or_one_run_raises():
    with pytest.raises(ValueError, match="i"):
        compute_targets(_logits("other", 1, 0, 0, 1), _items(["i"]), Q)
    with pytest.raises(ValueError, match="i"):
        compute_targets(_logits("i", 1, 0, 0, 1).iloc[:1], _items(["i"]), Q)


def test_steered_rows_ignored_and_columns():
    lg = pd.concat([_logits("i", 3, 0, 0, 1), _logits("i", 0, 5, 5, 0).assign(setting="steered")], ignore_index=True)
    t = compute_targets(lg, _items(["i"]), Q)
    assert len(t) == 1 and t.d1[0] == pytest.approx(3.0)
    assert list(t.columns) == ["item_id", "dataset", "role", "group_key", "d1", "d2", "p", "c", "c_gold", "abs_c",
                               "consistent", "y1", "y2", "slot", "dropped", "drop_reason"]
