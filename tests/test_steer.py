import numpy as np
import pytest
import torch
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from positional_probe.config import load_config
from positional_probe.model import load_model
from positional_probe.steer import (PrefixCache, delta_vector, mean_diff_direction,
                                    projection_std, random_directions, ridge_direction)


@pytest.fixture(scope="module")
def tiny():
    return load_model(load_config("configs/tiny_test.yaml").model)


def test_ridge_direction_raw_space():
    pipe = make_pipeline(StandardScaler(), Ridge(alpha=1e-6)).fit(np.c_[np.arange(10.), np.arange(10.) * 10], np.arange(10.))
    u = ridge_direction(pipe); assert np.isclose(np.linalg.norm(u), 1.0)
    np.testing.assert_allclose(u, pipe[-1].coef_ / pipe[0].scale_ / np.linalg.norm(pipe[-1].coef_ / pipe[0].scale_))


def test_delta_gated_scales_and_signs():
    u = np.array([1., 0.])
    assert np.allclose(delta_vector("gated", 2., 3., u, p_hat=-1., p_std=2.), [-3., 0.])
    assert np.allclose(delta_vector("gated", 2., 3., u, p_hat=0., p_std=2.), [0., 0.])
    assert np.allclose(delta_vector("fixed", 2., 3., u, None, None), [6., 0.])


def test_delta_vector_errors():
    u = np.array([1., 0.])
    with pytest.raises(ValueError):
        delta_vector("gated", 2., 3., u, p_hat=1., p_std=0.)
    with pytest.raises(ValueError):
        delta_vector("bogus", 2., 3., u, None, None)


def test_mean_diff_direction_quartiles():
    X = np.array([[0., 5.], [0., 5.], [1., 5.], [1., 5.], [4., 5.], [4., 5.], [5., 5.], [5., 5.]])
    y = np.arange(8.)
    u = mean_diff_direction(X, y, q=0.25)
    np.testing.assert_allclose(u, [1., 0.])
    with pytest.raises(ValueError):
        mean_diff_direction(X[:0], y[:0])


def test_random_directions_unit_float64():
    R = random_directions(16, 4, np.random.default_rng(0))
    assert R.shape == (4, 16) and R.dtype == np.float64
    np.testing.assert_allclose(np.linalg.norm(R, axis=1), 1.0)


def test_projection_std():
    X = np.c_[np.array([1., 2., 3., 4.]), np.zeros(4)]
    assert np.isclose(projection_std(X, np.array([1., 0.])), np.std([1., 2., 3., 4.]))


@pytest.mark.network
def test_cached_final_token_matches_full_pass_and_alpha0(tiny):
    model, tok, meta = tiny
    ids = tok("User: compare these\nAssistant:", return_tensors="pt").input_ids
    full = model(ids).logits[0, -1]
    pc = PrefixCache.build(model, ids)
    torch.testing.assert_close(pc.final_logits(model, None, None), full, atol=1e-4, rtol=1e-4)
    zero = torch.zeros(meta.d_model)
    torch.testing.assert_close(pc.final_logits(model, 0, zero), full, atol=1e-4, rtol=1e-4)
    moved = pc.final_logits(model, 0, torch.ones(meta.d_model) * 5)
    assert not torch.allclose(moved, full)
    torch.testing.assert_close(pc.final_logits(model, None, None), full, atol=1e-4, rtol=1e-4)  # cache reusable
    moved_np = pc.final_logits(model, 0, np.ones(meta.d_model) * 5)  # ndarray delta accepted
    torch.testing.assert_close(moved_np, moved)
