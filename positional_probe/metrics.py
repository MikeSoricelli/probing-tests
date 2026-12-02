"""Probe classification and Shi et al. (arXiv 2406.07791) position-bias metrics (spec 7.2, 8.4)."""
from typing import Callable, NamedTuple

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


class BootResult(NamedTuple):
    mean: float
    lo: float
    hi: float
    n_valid: int


def _two_class(y) -> np.ndarray | None:
    if pd.isna(np.asarray(y, dtype=object)).any():
        raise ValueError("y contains missing labels (masked yield-run labels?); score only rows with real labels")
    y = np.asarray(y).astype(bool)
    return y if len(np.unique(y)) == 2 else None


def auroc(score, y) -> float:
    """ROC AUC of score for the positive class; NaN when y has one class (Review Focus 4)."""
    yb = _two_class(y)
    return float("nan") if yb is None else float(roc_auc_score(yb, np.asarray(score, float)))


def pr_auc(score, y) -> float:
    """Average precision of score for the positive class; NaN when y has one class."""
    yb = _two_class(y)
    return float("nan") if yb is None else float(average_precision_score(yb, np.asarray(score, float)))


def group_bootstrap_diff(metric: Callable, pred_a, pred_b, y, groups, n_boot: int, gen) -> BootResult:
    """Group bootstrap of metric(pred_a, y) - metric(pred_b, y); NaN resamples are skipped."""
    pred_a, pred_b, y, groups = (np.asarray(v) for v in (pred_a, pred_b, y, groups))
    ug, inv = np.unique(groups, return_inverse=True)
    rows = [np.flatnonzero(inv == i) for i in range(len(ug))]
    diffs = []
    for _ in range(n_boot):
        drawn = gen.integers(0, len(ug), size=len(ug))
        idx = np.concatenate([rows[g] for g in drawn])
        diff = metric(pred_a[idx], y[idx]) - metric(pred_b[idx], y[idx])
        if not np.isnan(diff):
            diffs.append(diff)
    if not diffs:
        return BootResult(float("nan"), float("nan"), float("nan"), 0)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return BootResult(float(np.mean(diffs)), float(lo), float(hi), len(diffs))


def paired_bootstrap(metric: Callable, rows_a, rows_b, n_boot: int, gen) -> BootResult:
    """Bootstrap of metric(rows_a) - metric(rows_b) over pairs (axis 0); both arms use the same draws.

    rows_a[i] and rows_b[i] belong to the same pair (e.g. per-run correctness steered vs unsteered).
    NaN resamples are skipped; with no pairs every field is NaN and n_valid is 0.
    """
    rows_a, rows_b = np.asarray(rows_a), np.asarray(rows_b)
    if len(rows_a) != len(rows_b):
        raise ValueError(f"paired_bootstrap needs the same pairs in both arms, got {len(rows_a)} and {len(rows_b)}")
    n = len(rows_a)
    diffs = []
    for _ in range(n_boot if n else 0):
        idx = gen.integers(0, n, size=n)
        diff = metric(rows_a[idx]) - metric(rows_b[idx])
        if not np.isnan(diff):
            diffs.append(diff)
    if not diffs:
        return BootResult(float("nan"), float("nan"), float("nan"), 0)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return BootResult(float(np.mean(diffs)), float(lo), float(hi), len(diffs))


def position_consistency(d1, d2) -> float:
    """Fraction of pairs where the same response wins in both orders (d1, d2 of opposite sign)."""
    return float(np.mean(np.sign(d1) * np.sign(d2) < 0))


def preference_fairness(d1, d2) -> dict:
    """Shi et al. PF in their convention (PF > 0 means recency); see module notes on pf vs pf_cond."""
    d1, d2 = np.asarray(d1, float), np.asarray(d2, float)
    n = len(d1)
    n_p = int(np.sum((d1 > 0) & (d2 > 0)))
    n_r = int(np.sum((d1 < 0) & (d2 < 0)))
    if n_p + n_r == 0:
        return {"pf_raw": 0.0, "pf": 0.0, "pf_cond": 0.0, "n_primacy": n_p, "n_recency": n_r}
    pcn, rcn = n_p / n, n_r / n
    ipr = n_p / (n_p + n_r)
    pf_raw = rcn * (1 - ipr) - pcn * ipr
    # Shi's global bounds are [-1, 1], so the normalized pf equals pf_raw.
    return {"pf_raw": pf_raw, "pf": pf_raw, "pf_cond": pf_raw / ((n_p + n_r) / n),
            "n_primacy": n_p, "n_recency": n_r}


def repetition_stability(choices: np.ndarray) -> float:
    """Mean over queries of (count of most frequent choice / n_samples)."""
    choices = np.asarray(choices)
    top = np.array([np.bincount(row).max() for row in choices])
    return float(np.mean(top / choices.shape[1]))


def gold_accuracy(logit_x, logit_y, gold) -> float:
    pred = np.where(np.asarray(logit_x) > np.asarray(logit_y), "X", "Y")
    return float(np.mean(pred == np.asarray(gold)))
