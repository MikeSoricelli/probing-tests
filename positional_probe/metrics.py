"""Probe, flag and Shi et al. (arXiv 2406.07791) position-bias metrics (spec 7.4, 8.4)."""
import warnings
from typing import Callable, NamedTuple

import numpy as np
from scipy.stats import ConstantInputWarning, spearmanr
from sklearn.metrics import precision_score, r2_score, recall_score, roc_auc_score


class BootResult(NamedTuple):
    mean: float
    lo: float
    hi: float
    n_valid: int


def spearman(pred, y) -> float:
    """Spearman correlation; NaN when either input is constant."""
    pred, y = np.asarray(pred, float), np.asarray(y, float)
    if len(pred) < 2 or np.ptp(pred) == 0 or np.ptp(y) == 0:
        return float("nan")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConstantInputWarning)
        return float(spearmanr(pred, y).statistic)


def r2(pred, y) -> float:
    return float(r2_score(y, pred))


def sign_accuracy(pred, y) -> float:
    return float(np.mean(np.sign(pred) == np.sign(y)))


def per_item(pred: np.ndarray, item_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean prediction per item, plus the unique item ids in sorted order."""
    ids, inv = np.unique(item_ids, return_inverse=True)
    sums = np.bincount(inv, weights=np.asarray(pred, float))
    return sums / np.bincount(inv), ids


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


def flag_metrics(p_hat, d, consistent) -> dict:
    """Rule flag (|p_hat/2| > |d - p_hat/2|) and score flag (AUROC of |p_hat|) for ~consistent."""
    p_hat, d = np.asarray(p_hat, float), np.asarray(d, float)
    positive = ~np.asarray(consistent, bool)
    flag = np.abs(p_hat / 2) > np.abs(d - p_hat / 2)
    auroc = float(roc_auc_score(positive, np.abs(p_hat))) if len(np.unique(positive)) == 2 else float("nan")
    return {
        "precision": float(precision_score(positive, flag, zero_division=0)),
        "recall": float(recall_score(positive, flag, zero_division=0)),
        "auroc": auroc,
    }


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
