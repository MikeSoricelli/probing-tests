"""Steering directions per scope (outer fold or whole pool), push signs and gated P-hat (spec 8.1-8.3).

A scope is an outer fold k (pool items held out in fold k use directions from the other folds' rows)
or "pool" (JudgeBench items use directions from every pool row). All directions are at the `pre`
position at the steering layer; P-hat and the slot probe use the primary position and layer.
"""
from __future__ import annotations

import json
from dataclasses import dataclass

import joblib
import numpy as np
import pandas as pd

from .config import RANDOM_DIRS, Config, rng
from .probe import _cell, _load_layer, _n_layers, available_layers, fit_logistic, primary_layer, test_table
from .runs import RunDir
from .steer import (InsufficientSlotData, all_runs_slot_direction, bias_sidedness, delta_vector,
                    direction_cosines, fit_slot_probe, logistic_direction, projection_std, push_sign,
                    random_directions, slot_contrast)

POSITION = "pre"  # steering directions are estimated where the hook first acts: the last prompt token
WHOLE_POOL = "pool"


def steer_layers(cfg: Config, run: RunDir) -> list[int]:
    """primary + cfg.steer.layer_offsets, clipped to the model and deduplicated, kept where activations exist."""
    n_layers, primary = _n_layers(run), primary_layer(cfg, run)
    have = set(available_layers(cfg, run))
    layers = sorted({int(np.clip(primary + off, 0, n_layers - 1)) for off in cfg.steer.layer_offsets} & have)
    if not layers:
        raise ValueError(f"no steering layer: steer.layer_offsets {cfg.steer.layer_offsets} around primary layer "
                         f"{primary} hit no extracted layer {sorted(have)}")
    return layers


def _direction_name(direction: str, seed: int) -> str:
    return f"random-{seed}" if direction == "random" else direction


@dataclass
class DirectionBank:
    sidedness: str
    layers: list[int]
    dirs: dict      # (scope, layer, name) -> (unit direction, s); name: slot, detection, random-<seed>
    fallback: dict  # scope -> True when the slot direction is the all-runs fallback
    cosines: dict   # scope -> layer -> {"a|b": cosine}
    runs: pd.DataFrame  # index (item_id, run): scope, p_hat, slot_p, sign (push sign of the slot direction)

    def item(self, item_id: str) -> dict:
        """Directions, s, fallback, P-hat and slot push sign for one item (both runs)."""
        if item_id not in self.runs.index.get_level_values(0):
            raise KeyError(f"item {item_id!r} is not a kept pool or JudgeBench pair")
        r = self.runs.loc[item_id]
        scope = r.scope.iloc[0]
        return {"scope": scope, "fallback": self.fallback[scope],
                "directions": {layer: {name: v for (sc, l, name), v in self.dirs.items() if sc == scope and l == layer}
                               for layer in self.layers},
                "p_hat": {int(k): float(v) for k, v in r.p_hat.items()},
                "sign": {int(k): int(v) for k, v in r.sign.items()}}

    def delta(self, item_id: str, run: int, setting) -> np.ndarray:
        """float32 vector added at `setting.layer` for this run (detection and random push with sign -1)."""
        r = self.runs.loc[(item_id, run)]
        u, s = self.dirs[(r.scope, setting.layer, _direction_name(setting.direction, setting.seed))]
        sign = int(r.sign) if setting.direction == "slot" else -1
        p_hat = float(r.p_hat) if setting.mode == "gated" else None
        return delta_vector(setting.mode, setting.alpha, s, u, sign, p_hat).astype(np.float32)

    def uses_fallback(self, item_id: str, direction: str) -> bool:
        return direction == "slot" and bool(self.fallback[self.runs.loc[item_id].scope.iloc[0]])

    def summary(self) -> dict:
        """JSON-safe sidedness, fallback flags and cosines per scope and layer."""
        return {"sidedness": self.sidedness, "layers": self.layers,
                "fallback": {str(k): bool(v) for k, v in self.fallback.items()},
                "cosines": {str(k): {str(layer): c for layer, c in v.items()} for k, v in self.cosines.items()}}


def _primacy(slot_run) -> np.ndarray:
    """Slot label of positive runs: picking the first slot is primacy, the second recency."""
    return np.where(np.asarray(slot_run) == "first", "primacy", "recency")


def build_directions(cfg: Config, run: RunDir, layers: list[int], sidedness: str | None = None) -> DirectionBank:
    """Directions for every scope at `layers` from the run's probes and cached activations (CPU).

    `sidedness` defaults to bias_sidedness over all kept pool positives (cfg.steer.one_sided).
    """
    pool = pd.read_parquet(run.file("probes/pool_table.parquet"))
    test = test_table(run)
    sweep = json.loads(run.file("probes/sweep.json").read_text())
    primary, ppos = primary_layer(cfg, run), cfg.probe.primary_position
    cell = _cell(ppos, primary)
    pool_y = pool.y.to_numpy().astype(bool)
    if not pool_y.any():
        raise ValueError("no position-driven runs in the pool: slot steering needs positives")
    if sidedness is None:
        sidedness = bias_sidedness(pd.Series(_primacy(pool.slot_run[pool_y])), cfg.steer.one_sided)

    folds = sorted(int(k) for k in pool.fold.unique())
    fold_C = dict(zip(folds, sweep["primary_fold_C"]))
    # scope -> (training rows, rows steered with this scope's directions, primary probe file, detection C)
    scopes = {k: (pool[pool.fold != k], pool[pool.fold == k], f"probes/fold_{k}_{cell}.joblib", fold_C[k])
              for k in folds}
    scopes[WHOLE_POOL] = (pool, test, f"probes/final_{cell}.joblib", sweep["final_C"])

    d_model = _load_layer(run, POSITION, layers[0], pool.row.to_numpy()[:1]).shape[1]
    rand = random_directions(d_model, cfg.steer.n_random, rng(cfg, RANDOM_DIRS))
    dirs, fallback, cosines, runs = {}, {}, {}, []
    for scope, (train, target, probe_file, C) in scopes.items():
        ty = train.y.to_numpy().astype(bool)
        pos_slots = _primacy(train.slot_run[ty])
        cosines[scope] = {}
        for layer in layers:
            X = _load_layer(run, POSITION, layer, train.row.to_numpy())
            all_runs = all_runs_slot_direction(X, train.slot_run.to_numpy())
            try:
                slot = slot_contrast(X[ty], pos_slots, cfg.steer.slot_min)
                fallback[scope] = False
            except InsufficientSlotData:
                slot = all_runs
                fallback[scope] = True
            det = logistic_direction(fit_logistic(X, train.y.to_numpy().astype(int), train.group_key.to_numpy(), [C]))
            named = {"slot": slot, "detection": det, **{f"random-{s}": rand[s] for s in range(cfg.steer.n_random)}}
            for name, u in named.items():
                dirs[(scope, layer, name)] = (u, projection_std(X, u))
            shown = {"all_runs": all_runs, "detection": det, **({} if fallback[scope] else {"slot": slot})}
            cosines[scope][layer] = direction_cosines(shown)

        Xp = _load_layer(run, ppos, primary, target.row.to_numpy())
        p_hat = joblib.load(run.file(probe_file)).predict_proba(Xp)[:, 1]
        if sidedness == "two-sided":
            Xs = _load_layer(run, ppos, primary, train.row.to_numpy()[ty])
            slot_probe = fit_slot_probe(Xs, pos_slots, train.group_key.to_numpy()[ty], cfg.probe.C_grid)
            slot_p = slot_probe.predict_proba(Xp)[:, 1]
        else:
            slot_p = np.full(len(target), np.nan)
        sign = [push_sign(sidedness, None if np.isnan(p) else float(p)) for p in slot_p]
        runs.append(pd.DataFrame({"item_id": target.item_id.to_numpy(), "run": target.run.to_numpy().astype(int),
                                  "scope": [scope] * len(target), "p_hat": p_hat, "slot_p": slot_p, "sign": sign}))
    table = pd.concat(runs, ignore_index=True).set_index(["item_id", "run"]).sort_index()
    return DirectionBank(sidedness, list(layers), dirs, fallback, cosines, table)


def item_directions(cfg: Config, run: RunDir, item_id: str, bank: DirectionBank | None = None) -> dict:
    """Directions, s, fallback flag, P-hat and push signs for `item_id`: pool items use their outer
    fold's scope, JudgeBench items the whole pool. Builds the bank when none is passed."""
    if bank is None:
        bank = build_directions(cfg, run, steer_layers(cfg, run))
    return bank.item(item_id)
