"""Steering mechanics: slot directions, the slot probe, push sign and delta vectors."""
from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd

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
    w = np.ravel(pipe[-1].coef_) / pipe[0].scale_
    return _unit(w, "logistic_direction")


def random_directions(d: int, n: int, gen: np.random.Generator) -> np.ndarray:
    """n unit-length Gaussian directions, shape [n, d], float64."""
    R = gen.standard_normal((n, d)).astype(np.float64)
    return R / np.linalg.norm(R, axis=1, keepdims=True)


def projection_std(X: np.ndarray, u: np.ndarray) -> float:
    """s: standard deviation of the rows of X projected on u."""
    return float(np.std(np.asarray(X) @ np.asarray(u)))


def bias_sidedness(slots: pd.Series, threshold: float) -> str:
    """"primacy"/"recency" when that slot's share of positives >= threshold, else "two-sided"."""
    if len(slots) == 0:
        raise ValueError("bias_sidedness needs at least one positive")
    share = (np.asarray(slots) == "primacy").mean()
    if share >= threshold:
        return "primacy"
    if 1 - share >= threshold:
        return "recency"
    return "two-sided"


def fit_slot_probe(X_pos, slot_pos, groups, C_grid):
    """Logistic probe of slot among positives (y = primacy); predict_proba[:, 1] is P(primacy)."""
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
