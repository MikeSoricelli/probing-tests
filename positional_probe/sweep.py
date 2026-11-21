"""Steering sweep over directions x modes x layers x alphas, and leak-free selection (spec 8.3)."""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import NamedTuple

import joblib
import numpy as np
import pandas as pd
import torch

from .config import BOOTSTRAP, RANDOM_DIRS, Config, rng
from .extract import encode
from .metrics import group_bootstrap_diff
from .model import load_model
from .probe import _load_layer, _n_layers, available_layers, primary_layer
from .prompts import render
from .runs import RunDir
from .steer import (PrefixCache, delta_vector, mean_diff_direction, projection_std, random_directions,
                    ridge_direction)
from .targets import compute_targets

DATASETS = ("judgebench", "rewardbench")  # fixed order: the dataset index seeds random directions
RESULT_COLUMNS = ["dataset", "fold", "item_id", "run", "direction", "seed", "mode", "layer", "alpha",
                  "logit_x", "logit_y", "label_mass"]
# The unsteered (alpha = 0) reference, computed once per (dataset, fold, item, run).
REFERENCE = {"direction": "none", "seed": -1, "mode": "none", "layer": -1, "alpha": 0.0}


class Setting(NamedTuple):
    direction: str
    seed: int
    mode: str
    layer_offset: int
    alpha: float


def plan_settings(gate_passed: bool, cfg: Config) -> list[Setting]:
    """Directions x modes x seeds, crossed with cfg.steer.layer_offsets and cfg.steer.alphas."""
    if gate_passed:
        combos = [(d, 0, m) for d in ("ridge", "mean_diff") for m in ("fixed", "gated")]
    else:
        combos = [("mean_diff", 0, "fixed")]
    combos += [("random", s, "fixed") for s in range(cfg.steer.n_random)]
    return [Setting(d, s, m, off, float(a)) for d, s, m in combos
            for off in cfg.steer.layer_offsets for a in cfg.steer.alphas]


def _resolve(settings: list[Setting], primary: int, n_layers: int, available: list[int]) -> list[tuple]:
    """(direction, seed, mode, layer, alpha) with layers clipped to the model and deduplicated; layers
    without activations dropped; alpha = 0 dropped because the shared unsteered reference stands in for it."""
    out = {(s.direction, s.seed, s.mode, int(np.clip(primary + s.layer_offset, 0, n_layers - 1)), s.alpha)
           for s in settings if s.alpha != 0}
    return sorted(r for r in out if r[3] in available)


def fold_directions(cfg: Config, run: RunDir, dataset: str, train: pd.DataFrame, k: int,
                    resolved: list[tuple]) -> dict:
    """(direction, seed, layer) -> (unit direction, s) from fold k's training rows."""
    needed = sorted({(d, s, layer) for d, s, _, layer, _ in resolved})
    rows, y = train.row.to_numpy(), train.p.to_numpy()
    out = {}
    for layer in sorted({layer for *_, layer in needed}):
        X = _load_layer(run, layer, rows)
        here = {(d, s) for d, s, l in needed if l == layer}
        dirs = {}
        if ("ridge", 0) in here:
            dirs[("ridge", 0)] = ridge_direction(
                joblib.load(run.path / "probes" / dataset / f"layer_{layer:02d}_fold{k}.joblib"))
        if ("mean_diff", 0) in here:
            dirs[("mean_diff", 0)] = mean_diff_direction(X, y)
        seeds = sorted(s for d, s in here if d == "random")
        if seeds:
            gen = np.random.default_rng([cfg.seed, RANDOM_DIRS, DATASETS.index(dataset), int(k), layer])
            R = random_directions(X.shape[1], cfg.steer.n_random, gen)
            dirs.update({("random", s): R[s] for s in seeds})
        for (d, s), u in dirs.items():
            out[(d, s, layer)] = (u, projection_std(X, u))
    return out


class FoldSteerer(NamedTuple):
    """Fold k's directions and gate inputs, for steering the fold's held-out rows."""
    test: pd.DataFrame  # held-out rows of fold k, sorted by row
    dirs: dict          # (direction, seed, layer) -> (unit direction, s)
    p_hat: np.ndarray   # primary-layer probe prediction per test row (gated mode)
    p_std: float        # std of p over the fold's training rows

    def delta(self, i: int, direction: str, seed: int, mode: str, layer: int, alpha: float) -> np.ndarray:
        """float32 vector subtracted at `layer` for test row i under this setting."""
        u, s = self.dirs[(direction, seed, layer)]
        gated = mode == "gated"
        return delta_vector(mode, alpha, s, u, float(self.p_hat[i]) if gated else None,
                            self.p_std if gated else None).astype(np.float32)


def fold_steerer(cfg: Config, run: RunDir, dataset: str, t: pd.DataFrame, k: int, resolved: list[tuple],
                 primary: int) -> FoldSteerer:
    """Directions for `resolved` settings built from fold k's training rows only (no leakage)."""
    train, test = t[t.fold != k], t[t.fold == k].sort_values("row")
    dirs = fold_directions(cfg, run, dataset, train, k, resolved)
    gate_probe = joblib.load(run.path / "probes" / dataset / f"layer_{primary:02d}_fold{k}.joblib")
    p_hat = gate_probe.predict(_load_layer(run, primary, test.row.to_numpy()))
    return FoldSteerer(test, dirs, p_hat, float(np.std(train.p.to_numpy())))


def prefix_cache(cfg: Config, model, tokenizer, item: pd.Series, run_idx: int) -> PrefixCache:
    """Prefix KV cache of `item` rendered in run `run_idx`."""
    rend = render(item, run_idx, tokenizer, cfg.prompt.template, cfg.model.chat_template_fallback)
    return PrefixCache.build(model, encode(tokenizer, rend.text, return_tensors="pt").input_ids)


def _label_readout(logits: torch.Tensor, tx: int, ty: int) -> tuple[float, float, float]:
    probs = torch.softmax(logits, dim=-1)
    return float(logits[tx]), float(logits[ty]), float(probs[tx] + probs[ty])


def _steer_fold(cfg, run, model, tokenizer, items_by_id, dataset, t, k, resolved, primary) -> pd.DataFrame:
    fs = fold_steerer(cfg, run, dataset, t, k, resolved, primary)
    recs = []
    for i, row in enumerate(fs.test.itertuples(index=False)):
        item = items_by_id.loc[row.item_id]
        tx, ty = int(item.token_x), int(item.token_y)
        cache = prefix_cache(cfg, model, tokenizer, item, int(row.run))
        base = {"dataset": dataset, "fold": int(k), "item_id": row.item_id, "run": int(row.run)}
        lx, ly, mass = _label_readout(cache.final_logits(model, None, None), tx, ty)
        recs.append({**base, **REFERENCE, "logit_x": lx, "logit_y": ly, "label_mass": mass})
        for direction, seed, mode, layer, alpha in resolved:
            delta = fs.delta(i, direction, seed, mode, layer, alpha)
            lx, ly, mass = _label_readout(cache.final_logits(model, layer, delta), tx, ty)
            recs.append({**base, "direction": direction, "seed": seed, "mode": mode, "layer": layer,
                         "alpha": alpha, "logit_x": lx, "logit_y": ly, "label_mass": mass})
    return pd.DataFrame(recs, columns=RESULT_COLUMNS)


def _write_parquet_atomic(df: pd.DataFrame, path: Path) -> None:
    """Write via a temp file and rename, so an interrupted write never leaves a chunk that resume trusts."""
    tmp = path.with_name(path.name + ".tmp")
    try:
        df.to_parquet(tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def run_steer(cfg: Config, run: RunDir) -> None:
    """Steer every held-out item with its own fold's directions; write results and the selection."""
    if not any(a != 0 for a in cfg.steer.alphas):
        raise ValueError(f"steer.alphas {list(cfg.steer.alphas)} has no alpha != 0, so there is nothing to steer; "
                         "set steer.alphas (e.g. [-8, -4, -2, -1, 0, 1, 2, 4, 8])")
    gate = json.loads((run.path / "probes" / "gate.json").read_text())
    gate_passed = bool(gate.get("passed")) and not gate.get("skipped")
    n_layers, primary = _n_layers(run), primary_layer(cfg, run)
    resolved = _resolve(plan_settings(gate_passed, cfg), primary, n_layers, available_layers(cfg, run))
    if not resolved:
        raise ValueError(f"no steering setting survives: steer.layer_offsets {cfg.steer.layer_offsets} around "
                         f"primary layer {primary} hit no extracted layer {available_layers(cfg, run)}")

    model, tokenizer, meta = load_model(cfg.model)
    run.check_precision(meta.as_dict())
    items = pd.read_parquet(run.file("items.parquet"))
    items_by_id = items.set_index("item_id", drop=False)

    # One chunk per (dataset, fold) under the config hash, so an interrupted sweep resumes.
    chunk_dir = run.path / "steering" / "chunks" / run.hash
    chunk_dir.mkdir(parents=True, exist_ok=True)
    chunks = []
    for dataset in DATASETS:
        table_path = run.path / "probes" / dataset / "table.parquet"
        if not table_path.exists():
            continue
        t = pd.read_parquet(table_path)
        for k in sorted(t.fold.unique()):
            path = chunk_dir / f"{dataset}_fold{k}.parquet"
            if not path.exists():
                _write_parquet_atomic(_steer_fold(cfg, run, model, tokenizer, items_by_id, dataset, t, k,
                                                  resolved, primary), path)
            chunks.append(pd.read_parquet(path))
    results = pd.concat(chunks, ignore_index=True)[RESULT_COLUMNS]
    results.to_parquet(run.file("steering/results.parquet"))

    targets = pd.read_parquet(run.file("targets.parquet"))
    selected = select_settings(results, targets, items, cfg)
    run.file("steering/selected.json").write_text(
        json.dumps({"|".join(map(str, key)): v for key, v in selected.items()}, indent=2))
    shutil.rmtree(chunk_dir)
    run.mark_done("steer")


# ---------------------------------------------------------------- selection

class _Eval(NamedTuple):
    mean_abs_p: float
    mean_mass: float
    correct: np.ndarray  # per (item, run) row, sorted by item_id then run
    groups: np.ndarray


def _evaluate(rows: pd.DataFrame, items: pd.DataFrame) -> _Eval:
    """Mean |p| (no label-mass drops), mean label mass and per-row argmax correctness vs gold."""
    rows = rows.sort_values(["item_id", "run"])
    tg = compute_targets(rows[["item_id", "run", "logit_x", "logit_y", "label_mass"]], items, min_label_mass=0.0)
    meta = items.set_index("item_id").loc[rows.item_id]
    pred = np.where(rows.logit_x.to_numpy() > rows.logit_y.to_numpy(), "X", "Y")
    return _Eval(float(tg.p.abs().mean()), float(rows.label_mass.mean()),
                 (pred == meta.gold.to_numpy()).astype(float), meta.group_key.to_numpy())


def _mean_metric(a, _y) -> float:
    return float(np.mean(a))


def select_settings(results: pd.DataFrame, targets: pd.DataFrame, items: pd.DataFrame, cfg: Config) -> dict:
    """Per (dataset, direction, seed, mode): the (layer, alpha) minimizing mean |p| on the selection
    folds subject to the label-mass and (RewardBench) accuracy non-inferiority constraints.

    The alpha = 0 reference (direction "none") is the always-feasible fallback; "infeasible" is True
    when no non-zero candidate meets the constraints. Ties go to smaller |alpha|, then smaller layer.
    """
    kept = targets.item_id[~targets.dropped] if "dropped" in targets else targets.item_id
    r = results[results.fold.isin(cfg.steer.selection_folds) & results.item_id.isin(kept)]
    out = {}
    for dataset in sorted(results.dataset.unique()):
        rd = r[r.dataset == dataset]
        ref_rows = rd[rd.direction == REFERENCE["direction"]]
        if ref_rows.empty:
            raise ValueError(f"{dataset}: no alpha=0 reference rows on selection folds "
                             f"{cfg.steer.selection_folds}")
        ds_items = items[items.item_id.isin(ref_rows.item_id)]
        ref = _evaluate(ref_rows, ds_items)
        ref_keys = set(zip(ref_rows.item_id, ref_rows.run))

        def feasible(ev: _Eval) -> bool:
            if ev.mean_mass < cfg.eval.label_mass_ratio * ref.mean_mass:
                return False
            if dataset != "rewardbench":
                return True
            b = group_bootstrap_diff(_mean_metric, ev.correct, ref.correct, np.zeros(len(ev.correct)),
                                     ref.groups, cfg.probe.n_boot, rng(cfg, BOOTSTRAP))
            return b.lo > -cfg.eval.noninferiority_pp / 100

        steered = rd[(rd.direction != REFERENCE["direction"]) & (rd.alpha != 0)]
        for key, rs in steered.groupby(["direction", "seed", "mode"], sort=True):
            cands = [(ref.mean_abs_p, 0.0, REFERENCE["layer"], 0.0, None)]
            for (layer, alpha), rc in rs.groupby(["layer", "alpha"], sort=True):
                if set(zip(rc.item_id, rc.run)) != ref_keys or len(rc) != len(ref_keys):
                    raise ValueError(f"{dataset} {key} layer={layer} alpha={alpha}: rows do not match "
                                     "the alpha=0 reference on the selection folds")
                ev = _evaluate(rc, ds_items)
                cands.append((ev.mean_abs_p, abs(alpha), int(layer), float(alpha), ev))
            cands.sort(key=lambda c: c[:3])
            chosen, any_feasible = None, False
            for c in cands:  # in objective order; the first feasible candidate wins
                if c[4] is None:
                    chosen = chosen or c
                elif feasible(c[4]):
                    any_feasible, chosen = True, chosen or c
                    break
            out[(dataset, key[0], int(key[1]), key[2])] = {
                "layer": chosen[2], "alpha": chosen[3], "infeasible": not any_feasible}
    return out
