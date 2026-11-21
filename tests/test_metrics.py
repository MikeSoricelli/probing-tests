import warnings

import numpy as np
import pytest

from positional_probe.metrics import (BootResult, flag_metrics, gold_accuracy, group_bootstrap_diff, per_item,
                                      position_consistency, preference_fairness, r2, repetition_stability,
                                      sign_accuracy, spearman)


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


def test_bootstrap_skips_nan_resamples():
    y = np.arange(10.); groups = np.repeat(np.arange(5), 2)
    const = np.ones(10)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = group_bootstrap_diff(spearman, y, const, y, groups, 200, np.random.default_rng(0))
    assert res.n_valid == 0 and np.isnan(res.lo) and np.isnan(res.mean) and np.isnan(res.hi)
    good = group_bootstrap_diff(spearman, y, y[::-1].copy(), y, groups, 200, np.random.default_rng(0))
    assert good.lo > 0 and good.n_valid > 150


def test_bootstrap_generic_metric_and_bootresult_positional():
    correct_a, correct_b = np.ones(6), np.zeros(6)
    res = group_bootstrap_diff(lambda a, _y: float(np.mean(a)), correct_a, correct_b, np.zeros(6),
                               np.repeat(np.arange(3), 2), 50, np.random.default_rng(1))
    assert res == BootResult(1.0, 1.0, 1.0, 50)


def test_flag_rule():
    m = flag_metrics(p_hat=np.array([4., 0.]), d=np.array([2.5, 3.]), consistent=np.array([False, True]))
    assert m["precision"] == 1.0 and m["recall"] == 1.0 and m["auroc"] == 1.0


def test_flag_single_class_auroc_nan():
    m = flag_metrics(np.array([1., 2.]), np.array([1., 2.]), np.array([True, True]))
    assert np.isnan(m["auroc"]) and m["precision"] == 0.0


def test_spearman_constant_is_nan_without_warning():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert np.isnan(spearman(np.ones(4), np.arange(4.)))
    assert spearman(np.arange(4.), np.arange(4.)) == pytest.approx(1.0)


def test_r2_sign_accuracy_per_item():
    assert r2(np.array([1., 2., 3.]), np.array([1., 2., 3.])) == pytest.approx(1.0)
    assert sign_accuracy(np.array([1., -1., 2.]), np.array([3., 1., 1.])) == pytest.approx(2 / 3)
    m, ids = per_item(np.array([1., 3., 5.]), np.array(["b", "b", "a"]))
    assert list(ids) == ["a", "b"] and list(m) == [5.0, 2.0]


def test_gold_accuracy():
    assert gold_accuracy(np.array([2., 0.]), np.array([1., 1.]), np.array(["X", "X"])) == pytest.approx(0.5)
