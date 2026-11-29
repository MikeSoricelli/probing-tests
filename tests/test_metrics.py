import warnings

import numpy as np
import pandas as pd
import pytest

from positional_probe.metrics import (BootResult, auroc, gold_accuracy, group_bootstrap_diff, position_consistency,
                                      pr_auc, preference_fairness, repetition_stability)


def test_pf_signs_and_zero():
    assert preference_fairness(np.array([1., 1.]), np.array([1., 1.]))["pf"] == pytest.approx(-1.0)
    assert preference_fairness(np.array([-1.]), np.array([-1.]))["pf"] == pytest.approx(1.0)
    z = preference_fairness(np.array([1., -1.]), np.array([-1., 1.]))
    assert z["pf"] == 0.0 and z["pf_cond"] == 0.0 and not np.isnan(z["pf_raw"])


def test_pf_cond_half_inconsistent():
    r = preference_fairness(np.array([1., 1.]), np.array([1., -1.]))
    assert r["pf"] == pytest.approx(-0.5) and r["pf_cond"] == pytest.approx(-1.0)
    assert r["n_primacy"] == 1 and r["n_recency"] == 0


def test_pc():
    assert position_consistency(np.array([1., 1., -1.]), np.array([-1., 1., 1.])) == pytest.approx(2 / 3)


def test_rs():
    assert repetition_stability(np.array([[0, 0, 0], [0, 1, 2]])) == pytest.approx((1 + 1 / 3) / 2)


def test_auroc_one_class_nan():                                # Review Focus 4
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert np.isnan(auroc([0.1, 0.2], [0, 0]))
        assert np.isnan(pr_auc([0.1, 0.2], [0, 0]))
        assert np.isnan(auroc([0.1, 0.2], [True, True]))


def test_auroc_and_pr_auc_values():
    assert auroc([0.1, 0.4, 0.35, 0.8], [0, 0, 1, 1]) == pytest.approx(0.75)
    assert pr_auc([0.1, 0.4, 0.35, 0.8], [0, 0, 1, 1]) == pytest.approx((1 + 2 / 3) / 2)
    assert auroc(np.array([0.2, 0.9]), np.array([False, True])) == 1.0


def test_bootstrap_skips_nan_resamples():
    # one positive group: every resample that misses it has one class, so its AUROC is NaN and skipped
    y = np.zeros(10, int); y[0] = 1
    groups = np.repeat(np.arange(5), 2)
    score = np.arange(10.)[::-1].copy()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = group_bootstrap_diff(auroc, score, np.zeros(10), y, groups, 200, np.random.default_rng(0))
    assert 0 < res.n_valid < 200 and res.mean == pytest.approx(0.5)
    none = group_bootstrap_diff(auroc, score, score, np.zeros(10, int), groups, 50, np.random.default_rng(0))
    assert none.n_valid == 0 and np.isnan(none.lo) and np.isnan(none.mean) and np.isnan(none.hi)


def test_bootstrap_generic_metric_and_bootresult_positional():
    correct_a, correct_b = np.ones(6), np.zeros(6)
    res = group_bootstrap_diff(lambda a, _y: float(np.mean(a)), correct_a, correct_b, np.zeros(6),
                               np.repeat(np.arange(3), 2), 50, np.random.default_rng(1))
    assert res == BootResult(1.0, 1.0, 1.0, 50)


def test_gold_accuracy():
    assert gold_accuracy(np.array([2., 0.]), np.array([1., 1.]), np.array(["X", "X"])) == pytest.approx(0.5)


@pytest.mark.parametrize("bad", [np.nan, None, pd.NA])
@pytest.mark.parametrize("fn", [auroc, pr_auc])
def test_missing_label_raises(fn, bad):
    with pytest.raises(ValueError, match="missing"):
        fn(np.array([0.1, 0.2, 0.3]), pd.array([True, False, bad], dtype=object))


# ---------------------------------------------------------------- paired bootstrap over pairs

def test_paired_bootstrap_resamples_the_same_pairs_in_both_arms():
    from positional_probe.metrics import paired_bootstrap
    gen = np.random.default_rng(0)
    a = gen.random((30, 2))
    res = paired_bootstrap(np.mean, a, a.copy(), 100, np.random.default_rng(1))
    assert res == BootResult(0.0, 0.0, 0.0, 100)  # independent draws per arm would not give exactly 0
    shifted = paired_bootstrap(np.mean, a + 0.25, a, 100, np.random.default_rng(1))
    assert shifted.mean == pytest.approx(0.25) and shifted.lo == pytest.approx(0.25)


def test_paired_bootstrap_checks_lengths_and_skips_nan():
    from positional_probe.metrics import paired_bootstrap
    with pytest.raises(ValueError, match="pairs"):
        paired_bootstrap(np.mean, np.zeros(3), np.zeros(4), 10, np.random.default_rng(0))
    empty = paired_bootstrap(np.mean, np.zeros(0), np.zeros(0), 10, np.random.default_rng(0))
    assert empty.n_valid == 0 and np.isnan(empty.lo)
