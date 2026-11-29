import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from positional_probe.steer import (InsufficientSlotData, all_runs_slot_direction, bias_sidedness,
                                    delta_vector, direction_cosines, fit_slot_probe, logistic_direction,
                                    projection_std, push_sign, random_directions, slot_contrast)


def _planted(n_each=40, d=16, seed=0):
    gen = np.random.default_rng(seed)
    plant = np.zeros(d); plant[0] = 1.0
    X = gen.standard_normal((2 * n_each, d))
    slot = np.array(["primacy"] * n_each + ["recency"] * n_each)
    X[:n_each] += 3 * plant
    return X, slot, plant


def test_slot_contrast_sign():
    X, slot, plant = _planted()
    u = slot_contrast(X, slot)
    assert u.dtype == np.float64 and np.isclose(np.linalg.norm(u), 1.0)
    assert u @ plant > 0.9


def test_slot_contrast_insufficient():
    X = np.random.default_rng(0).standard_normal((59, 4))
    slot = np.array(["primacy"] * 30 + ["recency"] * 29)
    with pytest.raises(InsufficientSlotData, match="recency.*29"):
        slot_contrast(X, slot, min_n=30)
    assert issubclass(InsufficientSlotData, ValueError)
    slot_contrast(X, slot, min_n=29)


def test_slot_contrast_zero_norm():
    X = np.ones((4, 3)); slot = np.array(["primacy", "primacy", "recency", "recency"])
    with pytest.raises(ValueError):
        slot_contrast(X, slot, min_n=1)


def test_all_runs_slot_direction():
    X, slot, plant = _planted()
    u = all_runs_slot_direction(X, np.where(slot == "primacy", "first", "second"))
    assert u @ plant > 0.9 and np.isclose(np.linalg.norm(u), 1.0)
    with pytest.raises(ValueError):
        all_runs_slot_direction(np.ones((2, 3)), np.array(["first", "second"]))


def test_logistic_direction_raw_space():
    gen = np.random.default_rng(0)
    X = gen.standard_normal((100, 3)) * [1, 10, 100]
    y = (X[:, 1] / 10 + gen.standard_normal(100) * 0.3 > 0).astype(int)
    pipe = make_pipeline(StandardScaler(), LogisticRegression()).fit(X, y)
    u = logistic_direction(pipe)
    w = pipe[-1].coef_[0] / pipe[0].scale_
    np.testing.assert_allclose(u, w / np.linalg.norm(w))
    assert np.isclose(np.linalg.norm(u), 1.0)


def test_random_and_projection_std():
    R = random_directions(8, 3, np.random.default_rng(0))
    assert R.shape == (3, 8) and np.allclose(np.linalg.norm(R, axis=1), 1)
    assert np.isclose(projection_std(np.diag([1., 3.]), np.array([1., 0.])), 0.5)


def test_bias_sidedness():
    s = lambda p, r: pd.Series(["primacy"] * p + ["recency"] * r)
    assert bias_sidedness(s(80, 20), 0.8) == "primacy"
    assert bias_sidedness(s(20, 80), 0.8) == "recency"
    assert bias_sidedness(s(79, 21), 0.8) == "two-sided"
    with pytest.raises(ValueError):
        bias_sidedness(pd.Series([], dtype=object), 0.8)


def test_push_sign_table():
    assert push_sign("primacy", None) == -1
    assert push_sign("recency", None) == 1
    assert push_sign("two-sided", 0.51) == -1
    assert push_sign("two-sided", 0.5) == 1
    assert push_sign("two-sided", 0.2) == 1


def test_fit_slot_probe_predicts_primacy():
    X, slot, plant = _planted(60)
    groups = np.arange(len(slot))
    pipe = fit_slot_probe(X, slot, groups, [0.01, 1.0])
    p = pipe.predict_proba(X)[:, 1]
    assert p[slot == "primacy"].mean() > 0.8 > 0.2 > p[slot == "recency"].mean()


def test_delta_modes_and_sign():
    u = np.array([1., 0.])
    assert np.allclose(delta_vector("fixed", 2., 3., u, sign=-1), [-6., 0.])
    assert np.allclose(delta_vector("gated", 2., 3., u, sign=1, p_hat=0.5), [3., 0.])


def test_gated_needs_p_hat():
    u = np.array([1., 0.])
    with pytest.raises(ValueError):
        delta_vector("gated", 1., 1., u, sign=1)
    for bad in (-0.1, 1.1):
        with pytest.raises(ValueError):
            delta_vector("gated", 1., 1., u, sign=1, p_hat=bad)
    with pytest.raises(ValueError):
        delta_vector("bogus", 1., 1., u, sign=1)


def test_delta_zero_alpha():
    u = np.array([0.6, 0.8])
    assert not delta_vector("fixed", 0., 5., u, sign=-1).any()
    assert not delta_vector("gated", 0., 5., u, sign=1, p_hat=1.0).any()


def test_direction_cosines():
    dirs = {"b": np.array([0., 1.]), "a": np.array([1., 0.]), "c": np.array([1., 1.]) / np.sqrt(2)}
    c = direction_cosines(dirs)
    assert set(c) == {"a|b", "a|c", "b|c"}
    assert np.isclose(c["a|b"], 0) and np.isclose(c["a|c"], np.sqrt(0.5))
