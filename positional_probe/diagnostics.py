"""Diagnostics at the primary (position, layer): matched |c|, shuffled labels, length-only, learning curve, PCA (spec 7.4).

All diagnostics reuse the sweep's pool folds. Written to probes/diagnostics.json.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedGroupKFold

from .config import LEARNING_CURVE, MATCH, SHUFFLE, Config, rng
from .metrics import auroc
from .probe import (_cell, _json_safe, _load_layer, fit_logistic, oof_scores, primary_layer, test_table)
from .runs import RunDir
from .targets import eps_sensitivity

LENGTH_COLUMNS = ["len_first", "len_second", "len_diff", "n_prompt_tokens"]


# ---------------------------------------------------------------- matched |c| and tertiles

def matched_indices(y, abs_c, dataset, gen: np.random.Generator) -> np.ndarray:
    """Indices of a |c|-matched sample: each positive with its nearest-|c| negative of the same dataset, no reuse."""
    y, abs_c, dataset = np.asarray(y).astype(bool), np.asarray(abs_c, float), np.asarray(dataset)
    chosen = []
    for ds in sorted(set(dataset)):
        pos = np.flatnonzero((dataset == ds) & y)
        neg = list(np.flatnonzero((dataset == ds) & ~y))
        for i in gen.permutation(pos):
            if not neg:
                break
            j = min(neg, key=lambda n: (abs(abs_c[n] - abs_c[i]), n))
            neg.remove(j)
            chosen += [i, j]
    return np.array(sorted(chosen), dtype=int)


def matched_auroc(score, y, abs_c, dataset, gen: np.random.Generator) -> dict:
    """AUROC within |c| tertiles, and on the |c|-matched sample (`n_pairs` = matched positive/negative couples per dataset)."""
    score, y, abs_c, dataset = np.asarray(score, float), np.asarray(y).astype(bool), np.asarray(abs_c, float), np.asarray(dataset)
    edges = np.quantile(abs_c, [0, 1 / 3, 2 / 3, 1])
    tert = np.clip(np.searchsorted(edges[1:3], abs_c, side="right"), 0, 2)
    tertiles = [{"tertile": k, "abs_c_lo": float(abs_c[tert == k].min()), "abs_c_hi": float(abs_c[tert == k].max()),
                 "n": int((tert == k).sum()), "auroc": auroc(score[tert == k], y[tert == k])}
                for k in range(3) if (tert == k).any()]
    sel = matched_indices(y, abs_c, dataset, gen)
    n_pairs = {ds: int(y[sel][dataset[sel] == ds].sum()) for ds in sorted(set(dataset))}
    return {"tertiles": tertiles,
            "matched": {"n_pairs": n_pairs, "auroc": auroc(score[sel], y[sel]) if len(sel) else float("nan")}}


# ---------------------------------------------------------------- shared helpers

def _auc(score, y) -> float:
    """AUROC, NaN when any score is non-finite (a fold that could not be scored) or y has one class."""
    return auroc(score, y) if np.isfinite(score).all() else float("nan")


def _n_scored(score) -> int:
    return int(np.isfinite(score).sum())


def _min_inner_train(y, groups, folds) -> int:
    """Smallest training set any inner CV of fit_logistic sees (same splitter as fit_logistic), over the outer folds."""
    sizes = []
    for k in np.unique(folds):
        te = folds == k
        yy, gg = y[~te], groups[~te]
        cv = StratifiedGroupKFold(min(5, len(np.unique(gg))))
        sizes += [len(tr) for tr, _ in cv.split(yy, yy, gg)]
    return min(sizes)


def _tuned(cfg: Config, pca_k: int | None = None):
    return lambda X, y, g: fit_logistic(X, y, g, cfg.probe.C_grid, pca_k=pca_k)


def _safe_oof(fit_fn, X, y, groups, folds) -> np.ndarray:
    """OOF scores like probe.oof_scores, but a fold whose training rows have one class (or one group) scores NaN."""
    score = np.full(len(y), np.nan)
    for k in np.unique(folds):
        te = folds == k
        if len(np.unique(y[~te])) < 2 or len(np.unique(groups[~te])) < 2:
            continue
        score[te] = fit_fn(X[~te], y[~te], groups[~te]).predict_proba(X[te])[:, 1]
    return score


def _arrays(t: pd.DataFrame):
    return t.y.to_numpy().astype(int), t.group_key.to_numpy(), t.fold.to_numpy()


def _pool(run: RunDir) -> pd.DataFrame:
    return pd.read_parquet(run.file("probes/pool_table.parquet"))


def _jb_auroc(fit_fn, X, y, groups, jb: pd.DataFrame, X_jb) -> float:
    """JudgeBench AUROC of a whole-pool refit (NaN when the fit is impossible)."""
    if len(np.unique(y)) < 2:
        return float("nan")
    return _auc(fit_fn(X, y, groups).predict_proba(X_jb)[:, 1], jb.y.to_numpy().astype(int))


def _with_lengths(run: RunDir, t: pd.DataFrame) -> pd.DataFrame:
    items = pd.read_parquet(run.file("items.parquet")).set_index("item_id")
    lx, ly = t.item_id.map(items.response_x.str.len()), t.item_id.map(items.response_y.str.len())
    run1 = (t.run == 1).to_numpy()
    return t.assign(len_first=np.where(run1, lx, ly), len_second=np.where(run1, ly, lx))


# ---------------------------------------------------------------- shuffled and length-only

def shuffle_pair_labels(pool: pd.DataFrame, gen: np.random.Generator) -> np.ndarray:
    """Row labels after permuting each pair's (y1, y2) as a unit across pairs; rows keep their folds."""
    pairs = pool.pivot(index="item_id", columns="run", values="y").astype(int)
    perm = gen.permutation(len(pairs))
    moved = pd.DataFrame(pairs.to_numpy()[perm], index=pairs.index, columns=pairs.columns)
    return np.array([moved.at[i, r] for i, r in zip(pool.item_id, pool.run)], dtype=int)


def shuffled_control(cfg: Config, run: RunDir) -> dict:
    """Primary-cell OOF (nested tuning, same folds) on pair-permuted labels; AUROC is scored on the permuted labels."""
    pos, layer = cfg.probe.primary_position, primary_layer(cfg, run)
    pool = _pool(run)
    y_shuf = shuffle_pair_labels(pool, rng(cfg, SHUFFLE))
    X = _load_layer(run, pos, layer, pool.row.to_numpy())
    score = _safe_oof(_tuned(cfg), X, y_shuf, pool.group_key.to_numpy(), pool.fold.to_numpy())
    return {"auroc": _auc(score, y_shuf), "n_scored": _n_scored(score)}


def length_only(cfg: Config, run: RunDir) -> dict:
    """Logistic on [len_first, len_second, len_diff, n_prompt_tokens]: pool OOF AUROC and JudgeBench AUROC (whole-pool refit)."""
    pool, jb = _with_lengths(run, _pool(run)), _with_lengths(run, test_table(run))
    y, groups, folds = _arrays(pool)
    X = pool[LENGTH_COLUMNS].to_numpy(float)
    fit = _tuned(cfg)
    score = _safe_oof(fit, X, y, groups, folds)
    return {"pool": _auc(score, y), "n_scored": _n_scored(score),
            "judgebench": _jb_auroc(fit, X, y, groups, jb, jb[LENGTH_COLUMNS].to_numpy(float))}


# ---------------------------------------------------------------- learning curve and PCA

def curve_groups(cfg: Config, groups, frac: float) -> np.ndarray:
    """Nested group_key subsample: the first ceil(frac * n) groups of one fixed permutation."""
    ug = np.unique(np.asarray(groups))
    order = rng(cfg, LEARNING_CURVE).permutation(len(ug))
    return ug[order[: int(np.ceil(frac * len(ug)))]]


def learning_curve(cfg: Config, run: RunDir) -> pd.DataFrame:
    pos, layer = cfg.probe.primary_position, primary_layer(cfg, run)
    pool, jb = _pool(run), test_table(run)
    X_jb = _load_layer(run, pos, layer, jb.row.to_numpy())
    rows = []
    for frac in cfg.probe.curve_fracs:
        sub = pool[pool.group_key.isin(curve_groups(cfg, pool.group_key.unique(), frac))]
        y, groups, folds = _arrays(sub)
        X = _load_layer(run, pos, layer, sub.row.to_numpy())
        fit = _tuned(cfg)
        score = _safe_oof(fit, X, y, groups, folds)
        rows.append({"frac": frac, "n_pos_rows": int(y.sum()), "pool_oof_auroc": _auc(score, y),
                     "judgebench_auroc": _jb_auroc(fit, X, y, groups, jb, X_jb), "n_scored": _n_scored(score)})
    return pd.DataFrame(rows, columns=["frac", "n_pos_rows", "pool_oof_auroc", "judgebench_auroc", "n_scored"])


def pca_probe(cfg: Config, run: RunDir) -> pd.DataFrame:
    """PCA(k) logistic probe at the primary cell. k >= min(smallest inner-CV training set, d) is skipped with a note."""
    pos, layer = cfg.probe.primary_position, primary_layer(cfg, run)
    pool, jb = _pool(run), test_table(run)
    y, groups, folds = _arrays(pool)
    X = _load_layer(run, pos, layer, pool.row.to_numpy())
    X_jb = _load_layer(run, pos, layer, jb.row.to_numpy())
    limit = min(_min_inner_train(y, groups, folds), X.shape[1])
    rows = []
    for k in cfg.probe.pca_k:
        if k >= limit:
            rows.append({"k": k, "pool_oof_auroc": float("nan"), "judgebench_auroc": float("nan"), "n_scored": 0,
                         "note": f"skipped: k={k} >= min(inner_train_rows, d)={limit}"})
            continue
        fit = _tuned(cfg, pca_k=k)
        score = _safe_oof(fit, X, y, groups, folds)
        rows.append({"k": k, "pool_oof_auroc": _auc(score, y), "judgebench_auroc": _jb_auroc(fit, X, y, groups, jb, X_jb),
                     "n_scored": _n_scored(score), "note": None})
    return pd.DataFrame(rows, columns=["k", "pool_oof_auroc", "judgebench_auroc", "n_scored", "note"]).astype({"note": object})


# ---------------------------------------------------------------- stage

def _eps_rows(cfg: Config, run: RunDir) -> list[dict]:
    t = pd.read_parquet(run.file("targets.parquet"))
    out = []
    for ds in sorted(t.dataset.unique()):
        out += eps_sensitivity(t[t.dataset == ds], cfg.quality.eps_grid).assign(dataset=ds).to_dict("records")
    return out


def run_diagnostics(cfg: Config, run: RunDir) -> None:
    """Write probes/diagnostics.json (strict JSON, NaN -> null) from the primary cell's OOF scores and refits."""
    cell = _cell(cfg.probe.primary_position, primary_layer(cfg, run))
    oof = pd.read_parquet(run.file(f"probes/oof_{cell}.parquet"))
    pool = _pool(run)
    if not (oof.row.to_numpy() == pool.row.to_numpy()).all():
        raise ValueError(f"oof_{cell}.parquet rows do not line up with pool_table.parquet")
    targets = pd.read_parquet(run.file("targets.parquet")).set_index("item_id")
    abs_c = pool.item_id.map(targets.abs_c).to_numpy(float)
    m = matched_auroc(oof.score.to_numpy(), pool.y.to_numpy(), abs_c, pool.dataset.to_numpy(), rng(cfg, MATCH))
    out = {"tertiles": m["tertiles"], "matched": m["matched"], "shuffled": shuffled_control(cfg, run),
           "length_only": length_only(cfg, run),
           "learning_curve": learning_curve(cfg, run).to_dict("records"),
           "pca": pca_probe(cfg, run).to_dict("records"),
           "eps_sensitivity": _eps_rows(cfg, run)}
    run.file("probes/diagnostics.json").write_text(json.dumps(_json_safe(out), indent=2))
