"""Grouped ridge probes for p, output-only baselines and the layer sweep (spec 7.2-7.4)."""
from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from .config import FOLDS, SHUFFLE, Config, rng
from .metrics import per_item, r2, sign_accuracy, spearman
from .runs import RunDir
from .targets import add_run_d

POSITION = "last"  # v1 analyses use the last prompt token only (spec 7.1)


# ---------------------------------------------------------------- folds and fitting

def make_folds(groups: np.ndarray, n_splits: int, gen: np.random.Generator, *, dataset: str) -> np.ndarray:
    """Fold id per row: GroupKFold over groups relabeled by a seeded permutation of the unique groups."""
    ug, inv = np.unique(np.asarray(groups), return_inverse=True)
    k = len(ug)
    if k < n_splits:
        raise ValueError(f"{dataset}: only {k} groups after drops; need ≥ {n_splits}")
    relabeled = gen.permutation(k)[inv]
    folds = np.empty(len(inv), dtype=np.int64)
    for f, (_, test) in enumerate(GroupKFold(n_splits).split(np.zeros(len(inv)), groups=relabeled)):
        folds[test] = f
    return folds


def _alpha_path_predictions(Z: np.ndarray, yc: np.ndarray, Zv: np.ndarray, alphas: np.ndarray) -> np.ndarray:
    """Ridge (no intercept, centered Z and yc) predictions on Zv for every alpha, from one eigendecomposition.

    Dual form when n <= d: w = Z^T U diag(1/(lam+alpha)) U^T yc with Z Z^T = U diag(lam) U^T.
    Primal form otherwise: w = V diag(1/(lam+alpha)) V^T Z^T yc with Z^T Z = V diag(lam) V^T.
    Returns an array of shape (len(Zv), len(alphas)).
    """
    if Z.shape[0] <= Z.shape[1]:
        lam, U = np.linalg.eigh(Z @ Z.T)
        A, b = (Zv @ Z.T) @ U, U.T @ yc
    else:
        lam, V = np.linalg.eigh(Z.T @ Z)
        A, b = Zv @ V, V.T @ (Z.T @ yc)
    lam = np.clip(lam, 0.0, None)
    return A @ (b[:, None] / (lam[:, None] + alphas[None, :]))


def fit_ridge(X: np.ndarray, y: np.ndarray, groups: np.ndarray, alphas) -> Pipeline:
    """StandardScaler + Ridge with alpha chosen by inner GroupKFold(min(5, n_groups)) on mean MSE.

    Selects the same alpha as GridSearchCV(make_pipeline(StandardScaler(), Ridge()),
    {"ridge__alpha": alphas}, cv=GroupKFold(...), scoring="neg_mean_squared_error"), but
    scores all alphas of an inner fold from one eigendecomposition, then refits once.
    """
    alphas_arr = np.asarray(alphas, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    n_groups = len(np.unique(groups))
    cv = GroupKFold(min(5, n_groups))
    fold_mse = []
    for tr, va in cv.split(X, y, groups):
        scaler = StandardScaler().fit(X[tr])
        Z = scaler.transform(X[tr]).astype(np.float64)
        Zv = scaler.transform(X[va]).astype(np.float64)
        y_mean = y[tr].mean()
        pred = _alpha_path_predictions(Z, y[tr] - y_mean, Zv, alphas_arr) + y_mean
        fold_mse.append(np.mean((pred - y[va][:, None]) ** 2, axis=0))
    best = float(alphas_arr[int(np.argmin(np.mean(fold_mse, axis=0)))])  # first best, as GridSearchCV
    return make_pipeline(StandardScaler(), Ridge(alpha=best)).fit(X, y)


def b1_features(d) -> np.ndarray:
    return np.asarray(d, dtype=np.float64)[:, None]


def b2_features(d, label_mass) -> np.ndarray:
    d = np.asarray(d, dtype=np.float64)
    return np.column_stack([d, np.abs(d), d ** 2, np.asarray(label_mass, dtype=np.float64)])


def fit_linear(X, y) -> LinearRegression:
    return LinearRegression().fit(X, y)


def oof_predict(fit_fn, X, y, groups, folds) -> tuple[np.ndarray, list]:
    """Out-of-fold predictions; models are returned in ascending fold order."""
    y, groups, folds = np.asarray(y), np.asarray(groups), np.asarray(folds)
    pred = np.full(len(y), np.nan)
    models = []
    for k in np.unique(folds):
        test = folds == k
        model = fit_fn(X[~test], y[~test], groups[~test])
        pred[test] = model.predict(X[test])
        models.append(model)
    return pred, models


def average_runs(X: np.ndarray, item_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-item mean activation, with the unique item ids in sorted order."""
    ids, inv = np.unique(np.asarray(item_ids), return_inverse=True)
    order = np.argsort(inv, kind="stable")
    counts = np.bincount(inv)
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    sums = np.add.reduceat(np.asarray(X)[order], starts, axis=0)
    return sums / counts[:, None], ids


# ---------------------------------------------------------------- run-folder data

def dataset_table(run: RunDir, dataset: str) -> pd.DataFrame:
    """Per-row (item, run) table of non-dropped items of `dataset`, with folds; also written to probes/."""
    cfg = run.cfg
    targets = pd.read_parquet(run.file("targets.parquet"))
    t = targets[(targets.dataset == dataset) & ~targets.dropped]
    idx = pd.read_parquet(run.file("activations/index.parquet"))
    idx = idx[idx.item_id.isin(t.item_id)]
    lg = add_run_d(pd.read_parquet(run.file("logits.parquet")))[["item_id", "run", "d", "label_mass", "n_tokens"]]
    items = pd.read_parquet(run.file("items.parquet"))[["item_id", "response_x", "response_y", "meta_split"]]
    df = (idx.merge(lg, on=["item_id", "run"])
             .merge(t[["item_id", "group_key", "p", "consistent", "abs_c"]], on="item_id")
             .merge(items, on="item_id"))
    if len(df) != 2 * len(t):
        raise ValueError(f"{dataset}: expected 2 activation rows per non-dropped item, got {len(df)} for {len(t)}")
    len_x, len_y = df.response_x.str.len(), df.response_y.str.len()
    run1 = df.run == 1
    df["len_first"] = np.where(run1, len_x, len_y)
    df["len_second"] = np.where(run1, len_y, len_x)
    df = df.sort_values("row").reset_index(drop=True)
    df = df[["row", "item_id", "run", "group_key", "p", "d", "label_mass", "consistent", "abs_c",
             "len_first", "len_second", "n_tokens", "meta_split"]]
    df["fold"] = make_folds(df.group_key.to_numpy(), cfg.probe.n_splits, rng(cfg, FOLDS), dataset=dataset)
    df.to_parquet(run.file(f"probes/{dataset}/table.parquet"))
    return df


def _n_layers(run: RunDir) -> int:
    meta = json.loads((run.path / "metadata.json").read_text())
    if meta.get("n_layers") is not None:
        return int(meta["n_layers"])
    return len(list((run.path / "activations" / POSITION).glob("layer_*.npy")))


def _load_layer(run: RunDir, layer: int, rows: np.ndarray) -> np.ndarray:
    acts = np.load(run.path / "activations" / POSITION / f"layer_{layer:02d}.npy", mmap_mode="r")
    return np.asarray(acts[rows], dtype=np.float32)


def _scores(pred: np.ndarray, t: pd.DataFrame) -> dict:
    y, ids = t.p.to_numpy(), t.item_id.to_numpy()
    pred_item, _ = per_item(pred, ids)
    y_item, _ = per_item(y, ids)
    return {"spearman_row": spearman(pred, y), "spearman_item": spearman(pred_item, y_item),
            "r2_row": r2(pred, y), "r2_item": r2(pred_item, y_item), "sign_acc": sign_accuracy(pred, y)}


def _tertiles(pred: np.ndarray, t: pd.DataFrame) -> pd.DataFrame:
    """Spearman of the probe within item-level |c| tertiles (spec 7.3 uncertainty check)."""
    abs_c = t.groupby("item_id").abs_c.first()
    tert = pd.qcut(abs_c.rank(method="first"), 3, labels=False)
    row_tert = tert.reindex(t.item_id).to_numpy()
    out = []
    for k in range(3):
        m = row_tert == k
        sub = t[m]
        pred_item, _ = per_item(pred[m], sub.item_id.to_numpy())
        y_item, _ = per_item(sub.p.to_numpy(), sub.item_id.to_numpy())
        c = abs_c[tert == k]
        out.append({"tertile": k, "abs_c_lo": float(c.min()), "abs_c_hi": float(c.max()),
                    "n_items": int(len(c)), "spearman_row": spearman(pred[m], sub.p.to_numpy()),
                    "spearman_item": spearman(pred_item, y_item)})
    return pd.DataFrame(out)


# ---------------------------------------------------------------- stage

def train_dataset(cfg: Config, run: RunDir, dataset: str, n_layers: int, primary: int) -> None:
    t = dataset_table(run, dataset)
    y, groups, folds = t.p.to_numpy(), t.group_key.to_numpy(), t.fold.to_numpy()
    ids, rows = t.item_id.to_numpy(), t.row.to_numpy()
    out = run.path / "probes" / dataset

    def ridge(X, y_, g):
        return fit_ridge(X, y_, g, cfg.probe.ridge_alphas)

    def linear(X, y_, g):
        return fit_linear(X, y_)

    # item-level view for the averaged-activation probe; rows map back via item_inv
    uids, item_inv = np.unique(ids, return_inverse=True)
    first = t.groupby("item_id").first().reindex(uids)
    y_item, g_item, f_item = first.p.to_numpy(), first.group_key.to_numpy(), first.fold.to_numpy()
    y_shuffled = rng(cfg, SHUFFLE).permutation(y_item)[item_inv]  # rows of an item stay tied

    preds: list[tuple[int, str, np.ndarray]] = []
    length_X = np.column_stack([t.len_first, t.len_second, t.len_first > t.len_second, t.n_tokens]).astype(float)
    for name, X in (("b1", b1_features(t.d)), ("b2", b2_features(t.d, t.label_mass)), ("length", length_X)):
        preds.append((-1, name, oof_predict(linear, X, y, groups, folds)[0]))

    for layer in range(n_layers):
        X = _load_layer(run, layer, rows)
        pred, models = oof_predict(ridge, X, y, groups, folds)
        for k, model in zip(np.unique(folds), models):
            joblib.dump(model, out / f"layer_{layer:02d}_fold{k}.joblib")
        preds.append((layer, "probe", pred))
        Xa, _ = average_runs(X, ids)
        preds.append((layer, "avg_probe", oof_predict(ridge, Xa, y_item, g_item, f_item)[0][item_inv]))
        if layer == primary:
            preds.append((layer, "shuffled", oof_predict(ridge, X, y_shuffled, groups, folds)[0]))
            _tertiles(pred, t).to_parquet(out / "tertiles.parquet")

    pd.concat([pd.DataFrame({"row": rows, "item_id": ids, "layer": layer, "model": name, "pred": pred})
               for layer, name, pred in preds], ignore_index=True).to_parquet(out / "oof.parquet")
    pd.DataFrame([{"layer": layer, "model": name, **_scores(pred, t)}
                  for layer, name, pred in preds]).to_parquet(out / "sweep.parquet")


def run_train(cfg: Config, run: RunDir) -> None:
    n_layers = _n_layers(run)
    primary = cfg.probe.primary_layer if cfg.probe.primary_layer is not None else n_layers // 2
    present = set(pd.read_parquet(run.file("targets.parquet")).dataset)
    for dataset in (ds for ds in cfg.data.datasets if ds in present):
        train_dataset(cfg, run, dataset, n_layers, primary)
    run.mark_done("train")
