import numpy as np
import pandas as pd
import pytest
from conftest import ITEMS_X_GOLD, ITEMS_Y_GOLD

from positional_probe.targets import add_run_d, compute_targets


def _logits(lx1, ly1, lx2, ly2, mass=0.95):
    return pd.DataFrame({"item_id": ["i", "i"], "run": [1, 2], "logit_x": [lx1, lx2], "logit_y": [ly1, ly2], "label_mass": [mass, mass]})


def test_pure_primacy():  # first slot +1 logit, no content preference
    t = compute_targets(_logits(1, 0, 0, 1), ITEMS_X_GOLD).iloc[0]
    assert t.p == pytest.approx(2.0) and t.c == pytest.approx(0.0) and not t.consistent


def test_pure_content_cancels():  # X preferred by 2 logits in both runs
    t = compute_targets(_logits(2, 0, 2, 0), ITEMS_X_GOLD).iloc[0]
    assert t.p == pytest.approx(0.0) and t.c == pytest.approx(2.0) and t.consistent and t.debiased_correct


def test_a_minus_b_bug_would_differ():  # guards against computing l_X-l_Y in both runs
    lg = add_run_d(_logits(2, 0, 2, 0))
    assert lg.d.tolist() == [2.0, -2.0]


def test_recency_negative_and_gold_y():
    t = compute_targets(_logits(0, 1, 1, 0), ITEMS_Y_GOLD).iloc[0]
    assert t.p == pytest.approx(-2.0)
    t2 = compute_targets(_logits(2, 0, 2, 0), ITEMS_Y_GOLD).iloc[0]
    assert t2.c_gold == pytest.approx(-2.0) and not t2.debiased_correct


def test_low_label_mass_dropped():
    t = compute_targets(_logits(1, 0, 0, 1, mass=0.3), ITEMS_X_GOLD).iloc[0]
    assert t.dropped and t.drop_reason == "label_mass"


def test_drop_reason_from_extraction_takes_precedence():
    lg = pd.DataFrame({"item_id": ["i", "i"], "run": [1, 2], "logit_x": [np.nan] * 2, "logit_y": [np.nan] * 2,
                       "label_mass": [np.nan] * 2, "drop_reason": ["too_long", "too_long"]})
    t = compute_targets(lg, ITEMS_X_GOLD).iloc[0]
    assert t.dropped and t.drop_reason == "too_long"


def test_null_drop_reason_column_does_not_drop():
    lg = _logits(2, 0, 2, 0).assign(drop_reason=[None, None])
    t = compute_targets(lg, ITEMS_X_GOLD).iloc[0]
    assert not t.dropped and t.drop_reason is None


def test_zero_d_is_not_consistent():
    t = compute_targets(_logits(0, 0, 2, 0), ITEMS_X_GOLD).iloc[0]
    assert not t.consistent


def test_item_missing_from_logits_raises():
    with pytest.raises(ValueError, match="i"):
        compute_targets(_logits(1, 0, 0, 1).assign(item_id="other"), ITEMS_X_GOLD)


def test_item_with_only_one_run_raises():
    with pytest.raises(ValueError, match="i"):
        compute_targets(_logits(1, 0, 0, 1).iloc[:1], ITEMS_X_GOLD)


def test_low_label_mass_in_one_run_only_drops():
    lg = _logits(2, 0, 2, 0)
    lg.loc[1, "label_mass"] = 0.3
    t = compute_targets(lg, ITEMS_X_GOLD).iloc[0]
    assert t.dropped and t.drop_reason == "label_mass"
