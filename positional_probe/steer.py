"""Steering mechanics: slot directions, the slot probe, push sign and delta vectors."""
from __future__ import annotations

import contextlib
from itertools import combinations

import numpy as np
import pandas as pd
import torch

from positional_probe.model import get_layers
from positional_probe.probe import fit_logistic


class InsufficientSlotData(ValueError):
    """A slot group has too few positive runs to estimate a direction."""


def _unit(v: np.ndarray, what: str) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    n = np.linalg.norm(v)
    if not n > 0:
        raise ValueError(f"{what}: zero-norm direction")
    return v / n


def _mean_diff(X, labels, pos: str, neg: str, what: str) -> np.ndarray:
    X, labels = np.asarray(X, dtype=np.float64), np.asarray(labels)
    a, b = labels == pos, labels == neg
    if not a.any() or not b.any():
        raise ValueError(f"{what}: needs rows for both {pos!r} and {neg!r}")
    return _unit(X[a].mean(axis=0) - X[b].mean(axis=0), what)


def slot_contrast(X, slot, min_n: int = 30) -> np.ndarray:
    """Mean of primacy rows minus mean of recency rows (positives only), unit length; points to the first slot."""
    slot = np.asarray(slot)
    for name in ("primacy", "recency"):
        n = int((slot == name).sum())
        if n < min_n:
            raise InsufficientSlotData(f"slot group {name!r} has {n} rows, need at least {min_n}")
    return _mean_diff(X, slot, "primacy", "recency", "slot_contrast")


def all_runs_slot_direction(X, slot_run) -> np.ndarray:
    """Mean of rows whose run picked the first slot minus those that picked the second, unit length."""
    return _mean_diff(X, slot_run, "first", "second", "all_runs_slot_direction")


def logistic_direction(pipe) -> np.ndarray:
    """Probe direction in raw activation space: coef / scaler.scale_, unit length."""
    coef, scale = np.ravel(pipe[-1].coef_), np.asarray(pipe[0].scale_)
    if coef.size != scale.size:
        raise ValueError(f"logistic_direction: coef has {coef.size} features but the scaler has {scale.size}; "
                         "the probe must be StandardScaler -> LogisticRegression on raw activations")
    w = coef / scale
    return _unit(w, "logistic_direction")


def random_directions(d: int, n: int, gen: np.random.Generator) -> np.ndarray:
    """n unit-length Gaussian directions, shape [n, d], float64."""
    R = gen.standard_normal((n, d)).astype(np.float64)
    return R / np.linalg.norm(R, axis=1, keepdims=True)


def projection_std(X: np.ndarray, u: np.ndarray) -> float:
    """s: standard deviation of the rows of X projected on u."""
    return float(np.std(np.asarray(X) @ np.asarray(u)))


def _check_slots(slots) -> None:
    bad = sorted({str(x) for x in np.asarray(slots) if x not in ("primacy", "recency")})
    if bad:
        raise ValueError(f"slot labels must be 'primacy' or 'recency', got {bad}")


def bias_sidedness(slots: pd.Series, threshold: float) -> str:
    """"primacy"/"recency" when that slot's share of positives >= threshold, else "two-sided"."""
    if len(slots) == 0:
        raise ValueError("bias_sidedness needs at least one positive")
    _check_slots(slots)
    share = (np.asarray(slots) == "primacy").mean()
    if share >= threshold:
        return "primacy"
    if 1 - share >= threshold:
        return "recency"
    return "two-sided"


def fit_slot_probe(X_pos, slot_pos, groups, C_grid):
    """Logistic probe of slot among positives (y = primacy); predict_proba[:, 1] is P(primacy)."""
    _check_slots(slot_pos)
    y = (np.asarray(slot_pos) == "primacy").astype(int)
    return fit_logistic(X_pos, y, groups, C_grid)


def push_sign(sidedness: str, slot_proba_primacy: float | None) -> int:
    """Sign for the slot direction (u points to the first slot): -1 pushes away from primacy, +1 toward it."""
    if sidedness == "primacy":
        return -1
    if sidedness == "recency":
        return 1
    if sidedness == "two-sided":
        if slot_proba_primacy is None:
            raise ValueError("two-sided push_sign needs slot_proba_primacy")
        return -1 if slot_proba_primacy > 0.5 else 1
    raise ValueError(f"Unknown sidedness {sidedness!r}")


def delta_vector(mode: str, alpha: float, s: float, u: np.ndarray, sign: int,
                 p_hat: float | None = None) -> np.ndarray:
    """Vector ADDED to the residual stream: fixed alpha*s*sign*u, gated alpha*s*p_hat*sign*u."""
    if sign not in (-1, 1):
        raise ValueError(f"sign must be -1 or 1, got {sign!r}")
    if mode == "fixed":
        return alpha * s * sign * np.asarray(u)
    if mode == "gated":
        if p_hat is None or not 0.0 <= p_hat <= 1.0:
            raise ValueError(f"gated mode needs p_hat in [0, 1], got {p_hat!r}")
        return alpha * s * p_hat * sign * np.asarray(u)
    raise ValueError(f"Unknown steering mode {mode!r}; expected 'fixed' or 'gated'")


def direction_cosines(dirs: dict[str, np.ndarray]) -> dict[str, float]:
    """Pairwise cosine similarity keyed "a|b" over sorted name pairs."""
    out = {}
    for a, b in combinations(sorted(dirs), 2):
        va, vb = np.asarray(dirs[a], dtype=np.float64), np.asarray(dirs[b], dtype=np.float64)
        out[f"{a}|{b}"] = float(va @ vb / (np.linalg.norm(va) * np.linalg.norm(vb)))
    return out


@contextlib.contextmanager
def steer_hook(model, layer: int, deltas, start):
    """Add per-row `deltas` ([B, D], the batch's row order) to the output of decoder layer `layer`.

    start None (generation): a prefill pass (seq len > 1) adds to the last position only (the last
    prompt token under left padding); a decode step (seq len 1) adds to every row. start given
    (teacher-forced readout, LongTensor [B] of padded last-prompt-token indices): adds to positions
    >= start[b] in row b. The hook is always removed on exit.
    """
    deltas = torch.as_tensor(deltas)
    if deltas.ndim != 2:
        raise ValueError(f"deltas must be [B, D], got shape {tuple(deltas.shape)}")
    start_t = None if start is None else torch.as_tensor(start, dtype=torch.long)

    def hook(_module, _inputs, output):
        h = output[0] if isinstance(output, tuple) else output
        d = deltas.to(device=h.device, dtype=h.dtype)
        if d.shape[0] != h.shape[0]:
            raise ValueError(f"deltas has {d.shape[0]} rows but the batch has {h.shape[0]}")
        T = h.shape[1]
        if start_t is not None:
            mask = torch.arange(T, device=h.device)[None, :] >= start_t.to(h.device)[:, None]
            h = h + mask[:, :, None].to(h.dtype) * d[:, None, :]
        elif T > 1:
            h = h.clone()
            h[:, -1, :] += d
        else:
            h = h + d[:, None, :]
        return (h,) + tuple(output[1:]) if isinstance(output, tuple) else h

    handle = get_layers(model)[layer].register_forward_hook(hook)
    try:
        yield
    finally:
        handle.remove()


def steering_factories(model, layer: int, deltas):
    """(gen_factory, readout_factory) for generate_hf / extract_batch; deltas is [N, D] in caller order."""
    deltas = torch.as_tensor(deltas)
    return (lambda idx: steer_hook(model, layer, deltas[idx], None),
            lambda idx, pre: steer_hook(model, layer, deltas[idx], pre))


# --- legacy v1 (removed in Task 16) ---

def ridge_direction(pipe) -> np.ndarray:
    """Probe direction in raw activation space: coef / scaler.scale_, unit length."""
    w = pipe[-1].coef_ / pipe[0].scale_
    return w / np.linalg.norm(w)


def mean_diff_direction(X: np.ndarray, y: np.ndarray, q: float = 0.25) -> np.ndarray:
    """Mean of rows with y >= the (1-q) quantile minus mean of rows with y <= the q quantile, unit length."""
    X, y = np.asarray(X), np.asarray(y)
    if len(y) == 0:
        raise ValueError("mean_diff_direction needs at least one row")
    top, bottom = y >= np.quantile(y, 1 - q), y <= np.quantile(y, q)
    if not top.any() or not bottom.any():
        raise ValueError("mean_diff_direction: empty top or bottom group")
    d = X[top].mean(axis=0) - X[bottom].mean(axis=0)
    return d / np.linalg.norm(d)


def _v1_delta_vector(mode: str, alpha: float, s: float, u: np.ndarray, p_hat: float | None,
                 p_std: float | None) -> np.ndarray:
    """Vector subtracted from the residual stream: fixed alpha*s*u, or gated alpha*s*(p_hat/p_std)*u."""
    if mode == "fixed":
        return alpha * s * u
    if mode == "gated":
        if p_hat is None or p_std is None or p_std == 0:
            raise ValueError("gated mode needs p_hat and a non-zero p_std")
        return alpha * s * (p_hat / p_std) * u
    raise ValueError(f"Unknown steering mode {mode!r}; expected 'fixed' or 'gated'")


class PrefixCache:
    """KV cache of everything but the last prompt token, reusable across steering settings."""

    def __init__(self, cache, last_id: torch.Tensor, prefix_len: int):
        self.cache, self.last_id, self.prefix_len = cache, last_id, prefix_len

    @classmethod
    def build(cls, model, input_ids: torch.Tensor) -> "PrefixCache":
        input_ids = input_ids.to(model.device)
        with torch.no_grad():
            out = model(input_ids[:, :-1], use_cache=True)
        return cls(out.past_key_values, input_ids[:, -1:], input_ids.shape[1] - 1)

    def final_logits(self, model, layer: int | None, delta) -> torch.Tensor:
        """Last-token logits (float32, CPU, 1-D); subtracts `delta` from layer `layer`'s output if set."""
        handle = None
        if layer is not None:
            delta_t = torch.as_tensor(delta)

            def hook(_module, _inputs, output):
                h = output[0] if isinstance(output, tuple) else output
                h = h.clone()
                h[:, -1, :] -= delta_t.to(device=h.device, dtype=h.dtype)
                return (h,) + tuple(output[1:]) if isinstance(output, tuple) else h

            handle = get_layers(model)[layer].register_forward_hook(hook)
        try:
            with torch.no_grad():
                out = model(self.last_id, past_key_values=self.cache, use_cache=True, logits_to_keep=1)
        finally:
            if handle is not None:
                handle.remove()
            # transformers 5.x: crop takes a negative count of tokens to remove
            self.cache.crop(self.prefix_len - self.cache.get_seq_length())
        return out.logits[0, -1].float().cpu()
