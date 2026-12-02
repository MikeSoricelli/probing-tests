"""Logistic position-driven probe, output-only baselines and the layer sweep (spec 7.1-7.3).

Rows are (pair, run) of kept pairs; the label y is 1 when that run's verdict went against the pair's
reference verdict (the run was position-driven). Folds are fixed once per pair on the training pool.
"""
from __future__ import annotations

import json
from typing import NamedTuple

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from .config import BOOTSTRAP, FOLDS, Config, rng
from .metrics import BootResult, auroc, group_bootstrap_diff, pr_auc
from .runs import RunDir
from .targets import DropBudgetError, add_run_d, budget_breaches

MAX_ITER = 2000
TABLE_COLUMNS = ["row", "item_id", "run", "group_key", "dataset", "y", "slot_run", "d", "label_mass",
                 "reasoning_tokens", "hit_limit", "n_prompt_tokens", "len_diff"]
OOF_COLUMNS = ["row", "item_id", "run", "fold", "y", "score"]


# ---------------------------------------------------------------- folds and fitting

def make_folds(groups, strata, n_splits: int, gen: np.random.Generator, *, dataset: str) -> np.ndarray:
    """Fold id per element: StratifiedGroupKFold on `strata` (pair is inconsistent), grouped by `groups`.

    Called on pairs; rows inherit their pair's fold, so both runs of a pair (and every pair of a
    group_key) share a fold. The shuffle seed is drawn from `gen`.
    """
    groups, strata = np.asarray(groups), np.asarray(strata).astype(bool)
    if len(groups) != len(strata):
        raise ValueError(f"{dataset}: {len(groups)} groups but {len(strata)} strata")
    k = len(np.unique(groups))
    if k < n_splits:
        raise ValueError(f"{dataset}: only {k} groups after drops; need ≥ {n_splits}")
    cv = StratifiedGroupKFold(n_splits, shuffle=True, random_state=int(gen.integers(2**31 - 1)))
    folds = np.empty(len(groups), dtype=np.int64)
    for f, (_, test) in enumerate(cv.split(np.zeros(len(groups)), strata, groups)):
        folds[test] = f
    return folds


def _pipeline(C: float, pca_k: int | None = None) -> Pipeline:
    steps = [StandardScaler()]
    if pca_k is not None:
        steps.append(PCA(pca_k, random_state=0))
    steps.append(LogisticRegression(C=C, class_weight="balanced", max_iter=MAX_ITER))
    return make_pipeline(*steps)


def fit_logistic(X, y, groups, C_grid, pca_k: int | None = None) -> Pipeline:
    """StandardScaler → [PCA(k)] → balanced LogisticRegression, C tuned by grouped inner CV, refit on all rows.

    Inner CV is StratifiedGroupKFold(min(5, n_groups)) scored by mean AUROC; inner folds whose
    validation (or training) rows have one class are skipped, and the first best C wins (as GridSearchCV).
    """
    X, y, groups = np.asarray(X), np.asarray(y).astype(int), np.asarray(groups)
    grid = [float(c) for c in C_grid]
    if len(grid) > 1:
        cv = StratifiedGroupKFold(min(5, len(np.unique(groups))))
        scores = [[] for _ in grid]
        for tr, va in cv.split(X, y, groups):
            if len(np.unique(y[va])) < 2 or len(np.unique(y[tr])) < 2:
                continue
            for j, C in enumerate(grid):
                scores[j].append(auroc(_pipeline(C, pca_k).fit(X[tr], y[tr]).decision_function(X[va]), y[va]))
        means = [np.mean(s) if s else -np.inf for s in scores]
        best = grid[int(np.argmax(means))]
    else:
        best = grid[0]
    return _pipeline(best, pca_k).fit(X, y)


def fitted_C(model: Pipeline) -> float:
    return float(model.named_steps["logisticregression"].C)


def b1_features(d) -> np.ndarray:
    d = np.asarray(d, dtype=np.float64)
    return np.column_stack([d, np.abs(d)])


def b2_features(d, label_mass, reasoning_tokens, hit_limit, n_prompt_tokens, len_diff) -> np.ndarray:
    d = np.asarray(d, dtype=np.float64)
    rest = [np.asarray(v, dtype=np.float64) for v in (label_mass, reasoning_tokens, hit_limit, n_prompt_tokens,
                                                       len_diff)]
    return np.column_stack([d, np.abs(d), *rest])


def oof_scores(fit_fn, X, y, groups, folds) -> tuple[np.ndarray, list[Pipeline]]:
    """Out-of-fold P(y=1) per row and the fold models in ascending fold order."""
    y, groups, folds = np.asarray(y), np.asarray(groups), np.asarray(folds)
    score = np.full(len(y), np.nan)
    models = []
    for k in np.unique(folds):
        te = folds == k
        model = fit_fn(X[~te], y[~te], groups[~te])
        score[te] = model.predict_proba(X[te])[:, 1]
        models.append(model)
    return score, models


# ---------------------------------------------------------------- run-folder data

def _pair_rows(run: RunDir, pairs: pd.DataFrame, label: str) -> pd.DataFrame:
    """Per-run rows of `pairs` (kept targets rows), joined to the activation index, logits and items."""
    idx = pd.read_parquet(run.file("activations/index.parquet"))
    idx = idx[idx.item_id.isin(pairs.item_id)]
    lg = pd.read_parquet(run.file("logits.parquet"))
    lg = add_run_d(lg[lg.setting == "unsteered"])
    lg = lg[["item_id", "run", "d", "label_mass", "reasoning_tokens", "hit_limit", "n_prompt_tokens"]]
    items = pd.read_parquet(run.file("items.parquet"))[["item_id", "response_x", "response_y"]]
    df = (idx.merge(lg, on=["item_id", "run"])
             .merge(pairs[["item_id", "group_key", "dataset", "y1", "y2"]], on="item_id")
             .merge(items, on="item_id"))
    if len(df) != 2 * len(pairs) or set(zip(df.item_id, df.run)) != {(i, r) for i in pairs.item_id for r in (1, 2)}:
        raise ValueError(f"{label}: expected one activation row per run of each kept pair, got {len(df)} rows "
                         f"for {len(pairs)} pairs")
    run1 = df.run == 1
    df["y"] = df.y1.where(run1, df.y2)
    df["slot_run"] = np.where(df.d > 0, "first", "second")
    len_x, len_y = df.response_x.str.len(), df.response_y.str.len()
    df["len_diff"] = np.where(run1, len_x - len_y, len_y - len_x)
    return df.sort_values("row").reset_index(drop=True)[TABLE_COLUMNS]


def _kept(run: RunDir, role: str) -> pd.DataFrame:
    t = pd.read_parquet(run.file("targets.parquet"))
    return t[(t.role == role) & ~t.dropped].sort_values("item_id").reset_index(drop=True)


def pool_table(run: RunDir) -> pd.DataFrame:
    """Per-row (pair, run) table of kept pool pairs with pair-level folds; written to probes/pool_table.parquet."""
    cfg = run.cfg
    pairs = _kept(run, "pool")
    pairs["fold"] = make_folds(pairs.group_key.to_numpy(), ~pairs.consistent.to_numpy().astype(bool),
                               cfg.probe.n_splits, rng(cfg, FOLDS), dataset="pool")
    df = _pair_rows(run, pairs, "pool")
    df["y"] = df.y.astype(bool)
    df["fold"] = df.item_id.map(pairs.set_index("item_id").fold).astype(np.int64)
    df.to_parquet(run.file("probes/pool_table.parquet"))
    return df


def test_table(run: RunDir) -> pd.DataFrame:
    """Per-row table of kept test (JudgeBench) pairs; y is NA when the test labels are masked."""
    return _pair_rows(run, _kept(run, "test"), "test")


test_table.__test__ = False  # not a pytest test


def _n_layers(run: RunDir) -> int:
    meta = json.loads((run.path / "metadata.json").read_text())
    if meta.get("n_layers") is not None:
        return int(meta["n_layers"])
    return len(list((run.path / "activations" / run.cfg.probe.primary_position).glob("layer_*.npy")))


def available_layers(cfg: Config, run: RunDir) -> list[int]:
    """Layers with activations: cfg.probe.layers, else all of the model's layers."""
    return sorted(cfg.probe.layers) if cfg.probe.layers is not None else list(range(_n_layers(run)))


def primary_layer(cfg: Config, run: RunDir) -> int:
    """The primary probe layer: cfg.probe.primary_layer, else n_layers // 2."""
    return cfg.probe.primary_layer if cfg.probe.primary_layer is not None else _n_layers(run) // 2


def _load_layer(run: RunDir, position: str, layer: int, rows: np.ndarray) -> np.ndarray:
    acts = np.load(run.path / "activations" / position / f"layer_{layer:02d}.npy", mmap_mode="r")
    return np.asarray(acts[rows], dtype=np.float32)


def _json_safe(v):
    if isinstance(v, dict):
        return {k: _json_safe(x) for k, x in v.items()}
    if isinstance(v, list):
        return [_json_safe(x) for x in v]
    if isinstance(v, float) and np.isnan(v):
        return None
    return v


def _cell(position: str, layer: int) -> str:
    return f"{position}_{layer:02d}"


# ---------------------------------------------------------------- stage

def _check_budget(cfg: Config, run: RunDir) -> None:
    breaches = budget_breaches(pd.read_parquet(run.file("targets.parquet")), cfg.quality.drop_budget)
    if breaches:
        detail = "; ".join(f"{ds}: {rate:.1%} of pairs dropped, mostly {reason}" for ds, rate, reason in breaches)
        raise DropBudgetError(f"drop budget {cfg.quality.drop_budget:.0%} exceeded ({detail}); not training")


def _write_oof(run: RunDir, name: str, t: pd.DataFrame, score: np.ndarray) -> None:
    out = t[["row", "item_id", "run", "fold", "y"]].assign(score=score)
    out[OOF_COLUMNS].to_parquet(run.file(f"probes/oof_{name}.parquet"))


def run_train(cfg: Config, run: RunDir) -> None:
    """Budget check, pool table, OOF sweep over positions × layers, B1/B2 OOF, final probes; marks train done."""
    _check_budget(cfg, run)
    layers = available_layers(cfg, run)
    primary = primary_layer(cfg, run)
    if primary not in layers:
        raise ValueError(f"primary layer {primary} is not in probe.layers {layers}; "
                         f"include it in --layers or set probe.primary_layer to one of them")
    positions, primary_pos = list(cfg.probe.positions), cfg.probe.primary_position
    if primary_pos not in positions:
        raise ValueError(f"primary position {primary_pos!r} is not in probe.positions {positions}")
    n_layers = _n_layers(run)
    grid = cfg.probe.C_grid

    t = pool_table(run)
    y, groups, folds, rows = t.y.to_numpy().astype(int), t.group_key.to_numpy(), t.fold.to_numpy(), t.row.to_numpy()

    def tuned(X, y_, g):
        return fit_logistic(X, y_, g, grid)

    # Primary cell: nested C tuning in every outer fold and for the final whole-pool probe.
    X = _load_layer(run, primary_pos, primary, rows)
    score, models = oof_scores(tuned, X, y, groups, folds)
    for k, model in zip(np.unique(folds), models):
        joblib.dump(model, run.file(f"probes/fold_{k}_{_cell(primary_pos, primary)}.joblib"))
    final = tuned(X, y, groups)
    joblib.dump(final, run.file(f"probes/final_{_cell(primary_pos, primary)}.joblib"))
    fold_C = [fitted_C(m) for m in models]
    median_C = float(np.median(fold_C))
    scores = {(primary_pos, primary): score}

    # Secondary cells: in outer fold k, the C the primary cell chose on fold k's training rows (no leakage).
    def oof_primary_C(X_):
        score_ = np.full(len(y), np.nan)
        for k, C in zip(np.unique(folds), fold_C):
            te = folds == k
            score_[te] = _pipeline(C).fit(X_[~te], y[~te]).predict_proba(X_[te])[:, 1]
        return score_

    for pos in positions:
        for layer in layers:
            if (pos, layer) != (primary_pos, primary):
                scores[(pos, layer)] = oof_primary_C(_load_layer(run, pos, layer, rows))

    cells = []
    for (pos, layer), s in sorted(scores.items()):
        _write_oof(run, _cell(pos, layer), t, s)
        is_primary = (pos, layer) == (primary_pos, primary)
        cells.append({"position": pos, "layer": layer, "auroc": auroc(s, y), "pr_auc": pr_auc(s, y),
                      "n_rows": int(len(y)), "n_positive": int(y.sum()),
                      "C": None if is_primary else fold_C, "fixed_C": not is_primary,  # per outer fold
                      "C_source": None if is_primary else "primary_fold",
                      "post_final_norm": layer == n_layers - 1})

    baselines = {}
    for name, B in (("b1", b1_features(t.d)),
                    ("b2", b2_features(t.d, t.label_mass, t.reasoning_tokens, t.hit_limit, t.n_prompt_tokens,
                                       t.len_diff))):
        s, _ = oof_scores(tuned, B, y, groups, folds)
        _write_oof(run, name, t, s)
        joblib.dump(tuned(B, y, groups), run.file(f"probes/final_{name}.joblib"))
        baselines[name] = {"auroc": auroc(s, y), "pr_auc": pr_auc(s, y)}

    sweep = {"primary": {"position": primary_pos, "layer": primary}, "primary_fold_C": fold_C,
             "median_C": median_C, "final_C": fitted_C(final), "positive_rate": float(y.mean()),
             "n_layers": n_layers, "cells": cells, **baselines}
    run.file("probes/sweep.json").write_text(json.dumps(_json_safe(sweep), indent=2))
    run_gate_and_generalization(cfg, run)
    from .diagnostics import run_diagnostics  # imported here: diagnostics builds on this module
    run_diagnostics(cfg, run)
    run.mark_done("train")


# ---------------------------------------------------------------- gate and generalization

class GateResult(NamedTuple):
    passed: bool
    vs_b1: BootResult
    vs_b2: BootResult


def gate(score_probe, score_b1, score_b2, y, groups, n_boot: int, gen) -> GateResult:
    """Probe AUROC minus each baseline's, group bootstrap; passes iff both lower bounds are above 0."""
    vs_b1 = group_bootstrap_diff(auroc, score_probe, score_b1, y, groups, n_boot, gen)
    vs_b2 = group_bootstrap_diff(auroc, score_probe, score_b2, y, groups, n_boot, gen)
    return GateResult(bool(vs_b1.lo > 0 and vs_b2.lo > 0), vs_b1, vs_b2)


def _metrics(score, y) -> dict:
    return {"auroc": auroc(score, y), "pr_auc": pr_auc(score, y)}


def _boot_dict(b: BootResult) -> dict:
    return b._asdict()


def leave_one_source_out(dataset, y, groups, feats: dict, C_grid) -> dict:
    """Per held-out `dataset`: train each feature set on the rest (nested fit_logistic), score the held-out rows.

    Training rows whose group_key also appears in the held-out source are excluded (counted in
    `n_group_overlap_excluded`). Metrics are NaN when the held-out source has no positives or the
    remaining training rows have one class.
    """
    dataset, y, groups = np.asarray(dataset), np.asarray(y).astype(int), np.asarray(groups)
    out = {}
    for ds in sorted(set(dataset)):
        te = dataset == ds
        tr = ~te & ~np.isin(groups, groups[te])  # a question seen in the held-out source never trains
        res = {"n_rows": int(te.sum()), "n_positive": int(y[te].sum()),
               "n_group_overlap_excluded": int((~te).sum() - tr.sum())}
        for name, X in feats.items():
            if len(np.unique(y[tr])) < 2:
                res[name] = {"auroc": float("nan"), "pr_auc": float("nan")}
                continue
            model = fit_logistic(X[tr], y[tr], groups[tr], C_grid)
            res[name] = _metrics(model.predict_proba(X[te])[:, 1], y[te])
        out[ds] = res
    return out


def _baseline_features(t: pd.DataFrame) -> dict:
    return {"b1": b1_features(t.d),
            "b2": b2_features(t.d, t.label_mass, t.reasoning_tokens, t.hit_limit, t.n_prompt_tokens, t.len_diff)}


def run_gate_and_generalization(cfg: Config, run: RunDir) -> None:
    """Write probes/gate.json (JudgeBench, final probes) and probes/generalization.json (leave-one-source-out)."""
    primary_pos, primary = cfg.probe.primary_position, primary_layer(cfg, run)
    cell = _cell(primary_pos, primary)
    jb = test_table(run)
    if jb.y.isna().any():
        raise ValueError("the gate can't run on a yield run: test labels are masked")
    jb_y = jb.y.to_numpy().astype(int)
    jb_groups = jb.group_key.to_numpy()
    items = pd.read_parquet(run.file("items.parquet"))[["item_id", "meta_split"]]
    jb_split = jb.item_id.map(items.set_index("item_id").meta_split).to_numpy()

    X = _load_layer(run, primary_pos, primary, jb.row.to_numpy())
    feats = {"probe": X, **_baseline_features(jb)}
    final = {"probe": joblib.load(run.file(f"probes/final_{cell}.joblib")),
             "b1": joblib.load(run.file("probes/final_b1.joblib")),
             "b2": joblib.load(run.file("probes/final_b2.joblib"))}
    sc = {k: final[k].predict_proba(feats[k])[:, 1] for k in final}
    res = gate(sc["probe"], sc["b1"], sc["b2"], jb_y, jb_groups, cfg.probe.n_boot, rng(cfg, BOOTSTRAP))

    per_split = {}
    for sp in sorted(set(jb_split)):
        m = jb_split == sp
        per_split[sp] = {"n_rows": int(m.sum()), "n_positive": int(jb_y[m].sum()),
                         **{k: _metrics(sc[k][m], jb_y[m]) for k in sc}}

    pool = pd.read_parquet(run.file("probes/pool_table.parquet"))
    pool_y, pool_groups = pool.y.to_numpy().astype(int), pool.group_key.to_numpy()
    oof = {k: pd.read_parquet(run.file(f"probes/oof_{n}.parquet")).score.to_numpy()
           for k, n in (("probe", cell), ("b1", "b1"), ("b2", "b2"))}
    pres = gate(oof["probe"], oof["b1"], oof["b2"], pool_y, pool_groups, cfg.probe.n_boot, rng(cfg, BOOTSTRAP))

    gate_json = {"passed": res.passed, "vs_b1": _boot_dict(res.vs_b1), "vs_b2": _boot_dict(res.vs_b2),
                 "n_rows": int(len(jb)), "n_positive": int(jb_y.sum()), "positive_rate": float(jb_y.mean()),
                 "judgebench": {k: _metrics(sc[k], jb_y) for k in sc}, "per_meta_split": per_split,
                 "pool_oof": {"report_only": True, "passed": pres.passed, "vs_b1": _boot_dict(pres.vs_b1),
                              "vs_b2": _boot_dict(pres.vs_b2),
                              **{k: _metrics(oof[k], pool_y) for k in oof}}}
    run.file("probes/gate.json").write_text(json.dumps(_json_safe(gate_json), indent=2))

    pool_X = _load_layer(run, primary_pos, primary, pool.row.to_numpy())
    gen = leave_one_source_out(pool.dataset.to_numpy(), pool_y, pool_groups,
                               {"probe": pool_X, **_baseline_features(pool)}, cfg.probe.C_grid)
    run.file("probes/generalization.json").write_text(json.dumps(_json_safe(gen), indent=2))
