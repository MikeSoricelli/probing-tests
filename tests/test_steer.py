import contextlib

import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from conftest import render_fixture

from positional_probe.config import load_config
from positional_probe.extract import extract_batch
from positional_probe.generate import generate_hf
from positional_probe.model import get_layers, load_model
from positional_probe.prompts import STUB
from positional_probe.steer import (steer_hook, steering_factories, InsufficientSlotData, all_runs_slot_direction, bias_sidedness,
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


def test_label_and_sign_validation():
    bad = pd.Series(["primacy", "first"])
    with pytest.raises(ValueError, match="first"):
        bias_sidedness(bad, 0.8)
    X = np.random.default_rng(0).standard_normal((2, 3))
    with pytest.raises(ValueError, match="first"):
        fit_slot_probe(X, np.array(["primacy", "first"]), np.arange(2), [1.0])
    with pytest.raises(ValueError, match="sign"):
        delta_vector("fixed", 1., 1., np.ones(2), sign=2)
    with pytest.raises(ValueError, match="sign"):
        delta_vector("gated", 1., 1., np.ones(2), sign=0, p_hat=0.5)


def test_logistic_direction_rejects_pca_pipeline():
    X = np.random.default_rng(0).standard_normal((60, 6))
    y = (X[:, 0] > 0).astype(int)
    pipe = make_pipeline(StandardScaler(), PCA(3), LogisticRegression()).fit(X, y)
    with pytest.raises(ValueError, match="features"):
        logistic_direction(pipe)


@pytest.fixture(scope="module")
def tiny():
    return load_model(load_config("configs/tiny_test.yaml").model)


def _capture(model, layer):
    seen = []
    handle = get_layers(model)[layer].register_forward_hook(
        lambda _m, _i, out: seen.append((out[0] if isinstance(out, tuple) else out).detach().clone()))
    return seen, handle


def _delta(model, n, coord=3, val=5.0):
    d = torch.zeros(n, model.config.hidden_size)
    d[:, coord] = val
    return d


@pytest.mark.network
def test_alpha_zero_reproduces_generation_and_logits(tiny):
    model, tok, _ = tiny
    prompts = [render_fixture(tok, "short").text, render_fixture(tok, "long " * 30).text]
    zeros = torch.zeros(2, model.config.hidden_size)
    gen_f, read_f = steering_factories(model, 1, zeros)
    base = generate_hf(model, tok, prompts, max_new_tokens=8, batch_size=2)
    steered = generate_hf(model, tok, prompts, max_new_tokens=8, batch_size=2, hook_factory=gen_f)
    assert base == steered
    conts = [" some reasoning" + STUB, STUB]
    pairs = [(tok.convert_tokens_to_ids("▁Fox"), tok.convert_tokens_to_ids("▁Owl"))] * 2
    a = extract_batch(model, tok, prompts, conts, pairs, [0, 1])
    b = extract_batch(model, tok, prompts, conts, pairs, [0, 1], hook_factory=read_f)
    np.testing.assert_array_equal(a.logit_x, b.logit_x)
    np.testing.assert_array_equal(a.logit_y, b.logit_y)


def _layer_output(model, layer, ids, ctx=None):
    """Layer output of a forward pass; the capture hook is registered inside `ctx`, so after the steer hook."""
    seen = []
    with ctx if ctx is not None else contextlib.nullcontext():
        h = get_layers(model)[layer].register_forward_hook(
            lambda _m, _i, out: seen.append((out[0] if isinstance(out, tuple) else out).detach().clone()))
        try:
            with torch.inference_mode():
                model(input_ids=ids)
        finally:
            h.remove()
    return seen[0]


def _only_coord(diff, coord):
    rest = diff.clone()
    rest[..., coord] = 0
    return torch.allclose(rest, torch.zeros_like(rest))


@pytest.mark.network
def test_hook_positions(tiny):
    model, _, _ = tiny
    layer, coord, val = 1, 3, 5.0
    ids = torch.randint(5, 100, (2, 9))
    deltas = _delta(model, 2, coord, val)
    ref = _layer_output(model, layer, ids)
    prefill = _layer_output(model, layer, ids, steer_hook(model, layer, deltas, None)) - ref
    assert torch.allclose(prefill[:, :-1], torch.zeros_like(prefill[:, :-1]))
    assert torch.allclose(prefill[:, -1, coord], torch.full((2,), val)) and _only_coord(prefill, coord)
    readout = _layer_output(model, layer, ids, steer_hook(model, layer, deltas, torch.tensor([2, 5]))) - ref
    for b, st in enumerate([2, 5]):
        assert torch.allclose(readout[b, :st], torch.zeros_like(readout[b, :st]))
        assert torch.allclose(readout[b, st:, coord], torch.full((9 - st,), val))
    assert _only_coord(readout, coord)


@pytest.mark.network
def test_decode_step_adds_to_every_row(tiny):
    model, _, _ = tiny
    ids = torch.randint(5, 100, (2, 1))
    ref = _layer_output(model, 1, ids)
    diff = _layer_output(model, 1, ids, steer_hook(model, 1, _delta(model, 2), None)) - ref
    assert torch.allclose(diff[:, 0, 3], torch.full((2,), 5.0)) and _only_coord(diff, 3)


@pytest.mark.network
def test_nonzero_delta_changes_generation(tiny):
    model, tok, _ = tiny
    prompts = [render_fixture(tok, "short").text]
    gen_f, _ = steering_factories(model, 1, _delta(model, 1, 3, 50.0))
    base = generate_hf(model, tok, prompts, max_new_tokens=8, batch_size=1)
    assert generate_hf(model, tok, prompts, max_new_tokens=8, batch_size=1, hook_factory=gen_f) != base


@pytest.mark.network
def test_hook_removed_after_exception(tiny):
    model, _, _ = tiny
    layer = get_layers(model)[1]
    before = len(layer._forward_hooks)
    with pytest.raises(RuntimeError, match="boom"):
        with steer_hook(model, 1, torch.zeros(1, model.config.hidden_size), None):
            assert len(layer._forward_hooks) == before + 1
            raise RuntimeError("boom")
    assert len(layer._forward_hooks) == before
