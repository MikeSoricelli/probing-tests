"""Generation-based steering sweep, constrained selection and reporting runs (spec 8.4).

Every (item, setting) regenerates both orders under the steering hook, then runs the teacher-forced
readout with the same hook. The `hf-unsteered` baseline is the same code path without a hook and
stands in for alpha = 0. Results are written per (set, setting) chunk, so an interrupted sweep resumes.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
import torch

from .config import BOOTSTRAP, STEER_SETS, Config, rng
from .extract import _agrees, extract_batch
from .generate import generate_hf, model_max_len, prompt_table
from .metrics import paired_bootstrap
from .model import load_model
from .prompts import STUB, parse_written_verdict, truncate_generation
from .runs import RunDir, _gpu_name
from .shard import ShardError, _write_parquet_atomic, clear_chunks, merge_chunks, shard_items, write_chunk
from .steer import steering_factories
from .steer_dirs import DirectionBank, build_directions, item_directions, steer_layers  # noqa: F401 (re-export)
from .targets import add_run_d

SETS = ("selection", "report_pool", "report_test")
SELECT_STAGE, REPORT_STAGE = "steer-select", "steer-report"
RESULT_COLUMNS = ["item_id", "run", "set", "setting_id", "direction", "seed", "mode", "layer", "alpha",
                  "logit_x", "logit_y", "label_mass", "reasoning_tokens", "hit_limit", "written_agrees", "fallback"]


class Setting(NamedTuple):
    direction: str  # slot, detection, random (none for the baseline)
    seed: int
    mode: str       # fixed or gated
    layer: int
    alpha: float


BASELINE = Setting("none", -1, "none", -1, 0.0)


def setting_id(s: Setting) -> str:
    if s == BASELINE:
        return "hf-unsteered"
    return f"{s.direction}-{s.seed}-{s.mode}-L{s.layer:02d}-a{s.alpha:g}"


def _combos(gate_passed: bool, cfg: Config) -> list[tuple[str, int, str]]:
    combos = ([("slot", 0, "fixed"), ("slot", 0, "gated"), ("detection", 0, "fixed"), ("detection", 0, "gated")]
              if gate_passed else [("slot", 0, "fixed")])
    return combos + [("random", s, "fixed") for s in range(cfg.steer.n_random)]


def plan_settings(gate_passed: bool, layers: list[int], cfg: Config) -> list[Setting]:
    """Direction x mode combinations (slot and detection fixed + gated if the gate passed, else slot fixed;
    random seeds fixed) crossed with `layers` and the non-zero alphas (alpha 0 is the baseline)."""
    alphas = [float(a) for a in cfg.steer.alphas if a != 0]
    return [Setting(d, s, m, int(layer), a) for d, s, m in _combos(gate_passed, cfg) for layer in layers
            for a in alphas]


def steering_sets(pool_targets: pd.DataFrame, test_targets: pd.DataFrame, cfg: Config) -> dict[str, list[str]]:
    """Item ids of the selection set (selection_n kept pool pairs from selection_folds), the pool reporting
    set (reporting_pool_n from reporting_folds) and every kept JudgeBench pair; seeded by STEER_SETS.

    `pool_targets` has item_id and fold (one row per pair, or per run); `dropped` rows are excluded.
    """
    def kept(t):
        return t[~t.dropped.astype(bool)] if "dropped" in t else t

    overlap = sorted(set(cfg.steer.selection_folds) & set(cfg.steer.reporting_folds))
    if overlap:
        raise ValueError(f"steer.selection_folds {cfg.steer.selection_folds} and steer.reporting_folds "
                         f"{cfg.steer.reporting_folds} share fold(s) {overlap}; selection and reporting must be disjoint")
    pool = kept(pool_targets).drop_duplicates("item_id")
    gen = rng(cfg, STEER_SETS)

    def draw(folds, n):
        ids = sorted(pool.item_id[pool.fold.isin(folds)])
        pick = gen.choice(len(ids), size=min(n, len(ids)), replace=False)
        return sorted(ids[i] for i in pick)

    return {"selection": draw(cfg.steer.selection_folds, cfg.steer.selection_n),
            "report_pool": draw(cfg.steer.reporting_folds, cfg.steer.reporting_pool_n),
            "report_test": sorted(kept(test_targets).item_id.drop_duplicates())}


# ---------------------------------------------------------------- chunks and resume

def _typed(df: pd.DataFrame) -> pd.DataFrame:
    df = df[RESULT_COLUMNS].copy()
    df["reasoning_tokens"] = df.reasoning_tokens.astype("Int64")
    for col in ("hit_limit", "written_agrees"):
        df[col] = df[col].astype("boolean")
    df["fallback"] = df.fallback.astype(bool)
    return df.reset_index(drop=True)


# Upstream outputs a steering chunk depends on beyond the config: retraining with --force rewrites
# them under the same config hash, so chunks built on the old ones must not be reused.
UPSTREAM = ("probes/sweep.json", "probes/gate.json", "targets.parquet", "activations/index.parquet")


def upstream_fingerprint(run: RunDir, extra: tuple[str, ...] = ()) -> str:
    """sha256 over the bytes of the UPSTREAM files (plus `extra`); a missing file hashes as absent."""
    h = hashlib.sha256()
    for rel in (*UPSTREAM, *extra):
        p = run.path / rel
        h.update(rel.encode() + b"\0" + (p.read_bytes() if p.exists() else b"<absent>") + b"\0")
    return h.hexdigest()[:16]


def _write_json_atomic(path: Path, doc: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        tmp.write_text(json.dumps(doc, indent=2))
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _sidecar_doc(run: RunDir, upstream: str) -> dict:
    return {"config_hash": run.hash, "upstream": upstream}


def _chunk_current(path: Path, run: RunDir, upstream: str) -> bool:
    side = path.with_suffix(".json")  # written after the parquet, so its presence means the chunk is whole
    return path.exists() and side.exists() and json.loads(side.read_text()) == _sidecar_doc(run, upstream)


def _write_setting_chunk(path: Path, df: pd.DataFrame, run: RunDir, upstream: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    _write_parquet_atomic(df, path)
    _write_json_atomic(path.with_suffix(".json"), _sidecar_doc(run, upstream))


def run_jobs(run: RunDir, out_dir: Path, jobs, compute) -> pd.DataFrame:
    """Results of `jobs` [(set, item ids, setting)], one chunk per (set, setting) under out_dir.

    Chunks written under the current config hash and upstream fingerprint are reused; others are
    recomputed with compute(set, ids, setting) and written atomically.
    """
    upstream = upstream_fingerprint(run)
    frames = []
    for set_name, ids, setting in jobs:
        path = out_dir / set_name / f"{setting_id(setting)}.parquet"
        if not _chunk_current(path, run, upstream):
            _write_setting_chunk(path, _typed(compute(set_name, list(ids), setting)), run, upstream)
        frames.append(pd.read_parquet(path))
    if not frames:
        return _typed(pd.DataFrame(columns=RESULT_COLUMNS))
    return _typed(pd.concat(frames, ignore_index=True))


# ---------------------------------------------------------------- generation + readout

class Steerer:
    """Generates and reads out both orders of items under one setting; loads the model on first use."""

    def __init__(self, cfg: Config, run: RunDir, bank: DirectionBank, items: pd.DataFrame):
        self.cfg, self.run, self.bank, self.items = cfg, run, bank, items.set_index("item_id", drop=False)
        self.model = None

    def _load(self):
        if self.model is None:
            self.model, self.tok, meta = load_model(self.cfg.model)
            self.run.check_precision(meta.as_dict())
            self.max_len = model_max_len(self.model.config)

    def __call__(self, set_name: str, ids: list[str], setting: Setting) -> pd.DataFrame:
        if not ids:
            return pd.DataFrame(columns=RESULT_COLUMNS)
        self._load()
        cfg, items = self.cfg, self.items.loc[sorted(ids)]
        table = prompt_table(cfg, self.run, self.tok, max_len=self.max_len, items=items.reset_index(drop=True))
        if table.too_long.any():
            raise ValueError(f"{set_name}: prompts over the length limit for kept items "
                             f"{sorted(set(table.item_id[table.too_long]))[:3]}")
        prompts = table.prompt.tolist()
        gen_f = read_f = None
        if setting != BASELINE:
            deltas = np.stack([self.bank.delta(r.item_id, int(r.run), setting) for r in table.itertuples()])
            gen_f, read_f = steering_factories(self.model, setting.layer, torch.from_numpy(deltas))
        g = cfg.generate
        outs = generate_hf(self.model, self.tok, prompts, g.max_new_tokens, g.batch_size, hook_factory=gen_f)
        lab = items[["label_x", "label_y"]]
        cuts = [truncate_generation(raw, hit) for raw, _, hit in outs]
        texts = [text for text, _ in cuts]
        written = [parse_written_verdict(raw, tuple(lab.loc[i])) for (raw, _, _), i in zip(outs, table.item_id)]
        res = extract_batch(self.model, self.tok, prompts, [t + STUB for t in texts],
                            [(int(items.token_x[i]), int(items.token_y[i])) for i in table.item_id],
                            [max(setting.layer, 0)], hook_factory=read_f, batch_size=cfg.model.batch_size,
                            names=[f"item {r.item_id} run {r.run}" for r in table.itertuples()])
        return pd.DataFrame({
            "item_id": table.item_id, "run": table.run.astype(int), "set": set_name,
            "setting_id": setting_id(setting), "direction": setting.direction, "seed": setting.seed,
            "mode": setting.mode, "layer": setting.layer, "alpha": float(setting.alpha),
            "logit_x": res.logit_x, "logit_y": res.logit_y, "label_mass": res.label_mass,
            "reasoning_tokens": res.reasoning_tokens, "hit_limit": [why == "limit" for _, why in cuts],
            "written_agrees": [_agrees(w, lx, ly, lab.label_x[i], lab.label_y[i])
                               for w, lx, ly, i in zip(written, res.logit_x, res.logit_y, table.item_id)],
            "fallback": [self.bank.uses_fallback(i, setting.direction) for i in table.item_id]})


# ---------------------------------------------------------------- selection

def _pairs(rows: pd.DataFrame) -> pd.DataFrame:
    """One row per item: d1, d2 (first minus second shown) and per-run X/Y verdicts, sorted by item_id."""
    d = add_run_d(rows)
    wide = d.pivot(index="item_id", columns="run", values="d").sort_index()
    if list(wide.columns) != [1, 2] or wide.isna().any().any():
        raise ValueError("every item needs exactly run 1 and run 2")
    return pd.DataFrame({"d1": wide[1], "d2": wide[2]})


def _metrics(rows: pd.DataFrame, gold: pd.Series) -> dict:
    p = _pairs(rows)
    # run 1 shows X first, so X wins when d1 > 0; run 2 shows Y first, so X wins when d2 < 0
    pick = np.column_stack([np.where(p.d1 > 0, "X", "Y"), np.where(p.d2 < 0, "X", "Y")])
    g = gold.reindex(p.index).to_numpy()
    has_gold = np.isin(g, ["X", "Y"])
    return {"items": list(p.index), "pc": float(np.mean(np.sign(p.d1) * np.sign(p.d2) < 0)),
            "label_mass": float(rows.label_mass.mean()),
            "reasoning_tokens": float(rows.reasoning_tokens.astype(float).mean()),
            "hit_limit": float(rows.hit_limit.astype(float).mean()),
            "correct": (pick[has_gold] == g[has_gold][:, None]).astype(float)}


def selection_table(results: pd.DataFrame, targets: pd.DataFrame, items: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Per non-baseline selection-set setting: PC, the four section 8.4 constraints vs hf-unsteered, feasible."""
    kept = set(targets.item_id[~targets.dropped.astype(bool)]) if "dropped" in targets else set(targets.item_id)
    r = results[(results.set == "selection") & results.item_id.isin(kept)]
    gold = items.set_index("item_id").gold
    base_rows = r[r.setting_id == setting_id(BASELINE)]
    if base_rows.empty:
        raise ValueError("no hf-unsteered rows on the selection set")
    base = _metrics(base_rows, gold)
    e, out = cfg.eval, []
    for sid, rows in r[r.setting_id != setting_id(BASELINE)].groupby("setting_id", sort=True):
        m = _metrics(rows, gold)
        if m["items"] != base["items"]:
            raise ValueError(f"{sid}: selection-set items differ from the hf-unsteered baseline's")
        acc = paired_bootstrap(np.mean, m["correct"], base["correct"], cfg.probe.n_boot, rng(cfg, BOOTSTRAP))
        checks = {"mass_ok": m["label_mass"] >= e.label_mass_ratio * base["label_mass"],
                  "accuracy_ok": bool(acc.lo >= -e.noninferiority_pp / 100),  # NaN (no gold pairs) fails
                  "reasoning_ok": m["reasoning_tokens"] >= e.min_reasoning_ratio * base["reasoning_tokens"],
                  "hit_limit_ok": m["hit_limit"] <= base["hit_limit"] + e.max_hit_limit_pp / 100 + 1e-12}
        first = rows.iloc[0]
        out.append({"setting_id": sid, "direction": first.direction, "seed": int(first.seed), "mode": first["mode"],
                    "layer": int(first.layer), "alpha": float(first.alpha), "pc": m["pc"], "base_pc": base["pc"],
                    "label_mass": m["label_mass"], "reasoning_tokens": m["reasoning_tokens"],
                    "hit_limit": m["hit_limit"], "delta_acc": acc.mean, "delta_acc_lo": acc.lo, **checks,
                    "feasible": all(checks.values())})
    return pd.DataFrame(out)


def select_settings(results: pd.DataFrame, targets: pd.DataFrame, items: pd.DataFrame, cfg: Config) -> dict:
    """(direction, seed, mode) -> the feasible (layer, alpha) with the highest selection-set PC, or None
    when no setting meets the constraints. Ties go to the smaller |alpha|, then the smaller layer."""
    table = selection_table(results, targets, items, cfg)
    out = {}
    if table.empty:
        return out
    for key, t in table.groupby(["direction", "seed", "mode"], sort=True):
        ok = t[t.feasible].assign(abs_alpha=lambda x: x.alpha.abs())
        ok = ok.sort_values(["pc", "abs_alpha", "layer"], ascending=[False, True, True])
        out[(key[0], int(key[1]), key[2])] = (None if ok.empty else
                                              {"layer": int(ok.layer.iloc[0]), "alpha": float(ok.alpha.iloc[0]),
                                               "pc": float(ok.pc.iloc[0]), "setting_id": ok.setting_id.iloc[0]})
    return out


def best_random(selected: dict) -> int | None:
    """The random seed whose selected setting has the highest selection-set PC (ties: lower seed)."""
    cands = [(-v["pc"], seed) for (d, seed, _), v in selected.items() if d == "random" and v is not None]
    return min(cands)[1] if cands else None


# ---------------------------------------------------------------- stage

class _Context(NamedTuple):
    gate_passed: bool
    layers: list[int]
    bank: DirectionBank
    sets: dict
    items: pd.DataFrame
    targets: pd.DataFrame


def _context(cfg: Config, run: RunDir) -> _Context:
    if not any(a != 0 for a in cfg.steer.alphas):
        raise ValueError(f"steer.alphas {list(cfg.steer.alphas)} has no alpha != 0, so there is nothing to steer; "
                         "set steer.alphas (e.g. [0, 1, 2, 4, 8])")
    gate = json.loads(run.file("probes/gate.json").read_text())
    layers = steer_layers(cfg, run)
    targets = pd.read_parquet(run.file("targets.parquet"))
    pool = pd.read_parquet(run.file("probes/pool_table.parquet"))
    sets = steering_sets(pool[["item_id", "fold"]], targets[targets.role == "test"], cfg)
    return _Context(bool(gate.get("passed")), layers, build_directions(cfg, run, layers), sets,
                    pd.read_parquet(run.file("items.parquet")), targets)


def _mine(run: RunDir, ctx: _Context, shard: tuple[int, int] | None) -> set[str] | None:
    """Items of shard k of n (one entry per item, so both runs stay together); None when unsharded."""
    if shard is None:
        return None
    lg = pd.read_parquet(run.file("logits.parquet"))
    ids = sorted({i for s in ctx.sets.values() for i in s})
    ntok = lg[lg.setting == "unsteered"].groupby("item_id").n_prompt_tokens.max().reindex(ids).fillna(0)
    return set(shard_items(ids, [int(v) for v in ntok], shard[1], shard[0]))


def _select_jobs(ctx: _Context, cfg: Config, mine) -> list:
    keep = (lambda ids: ids) if mine is None else (lambda ids: [i for i in ids if i in mine])
    jobs = [(s, keep(ctx.sets[s]), BASELINE) for s in SETS]
    return jobs + [("selection", keep(ctx.sets["selection"]), s) for s in plan_settings(ctx.gate_passed, ctx.layers, cfg)]


def _report_jobs(ctx: _Context, selected: dict, mine) -> list:
    keep = (lambda ids: ids) if mine is None else (lambda ids: [i for i in ids if i in mine])
    jobs = []
    for (d, seed, mode), v in sorted(selected.items()):
        if v is not None:
            s = Setting(d, seed, mode, v["layer"], v["alpha"])
            jobs += [(name, keep(ctx.sets[name]), s) for name in ("report_pool", "report_test")]
    return jobs


def _selected_key(key) -> str:
    return "|".join(map(str, key))


def _read_selected(run: RunDir) -> dict:
    raw = json.loads(run.file("steering/selected.json").read_text())["settings"]
    return {(k.split("|")[0], int(k.split("|")[1]), k.split("|")[2]): v for k, v in raw.items()}


def _finish_select(cfg: Config, run: RunDir, ctx: _Context, results: pd.DataFrame) -> None:
    """Write the selection-phase results, the candidate table and selected.json."""
    _write_parquet_atomic(results, run.file("steering/results_select.parquet"))
    _write_parquet_atomic(selection_table(results, ctx.targets, ctx.items, cfg), run.file("steering/selection.parquet"))
    selected = select_settings(results, ctx.targets, ctx.items, cfg)
    doc = {"settings": {_selected_key(k): v for k, v in selected.items()}, "best_random": best_random(selected),
           "gate_passed": ctx.gate_passed, "sets": {k: len(v) for k, v in ctx.sets.items()}, **ctx.bank.summary()}
    _write_json_atomic(run.file("steering/selected.json"), doc)


def _finish_report(run: RunDir, report: pd.DataFrame) -> None:
    select = pd.read_parquet(run.file("steering/results_select.parquet"))
    _write_parquet_atomic(_typed(pd.concat([select, report], ignore_index=True)), run.file("steering/results.parquet"))
    run.mark_done("steer")


def run_steer(cfg: Config, run: RunDir, shard: tuple[int, int] | None = None) -> None:
    """In-process steering: HF baseline for all sets, the selection grid, selection, then the reporting sets.

    Chunks go to steering/<set>/<setting_id>.parquet. Sharded runs (--gpus) use the two worker stages
    `steer-select` and `steer-report` instead, with the merge and selection in the launcher.
    """
    if shard is not None:
        raise ValueError(f"run_steer runs unsharded; sharded steering runs the {SELECT_STAGE} and "
                         f"{REPORT_STAGE} worker stages (python -m positional_probe steer --gpus N)")
    ctx = _context(cfg, run)
    steerer, out_dir = Steerer(cfg, run, ctx.bank, ctx.items), run.path / "steering"
    _finish_select(cfg, run, ctx, run_jobs(run, out_dir, _select_jobs(ctx, cfg, None), steerer))
    _finish_report(run, run_jobs(run, out_dir, _report_jobs(ctx, _read_selected(run), None), steerer))


def _worker(cfg: Config, run: RunDir, shard: tuple[int, int], stage: str) -> None:
    ctx = _context(cfg, run)
    mine = _mine(run, ctx, shard)
    jobs = _select_jobs(ctx, cfg, mine) if stage == SELECT_STAGE else _report_jobs(ctx, _read_selected(run), mine)
    steerer = Steerer(cfg, run, ctx.bank, ctx.items)
    k, n = shard
    df = run_jobs(run, run.path / "shards" / stage / f"shard_{k:02d}-of-{n:02d}", jobs, steerer)
    # The run's recorded model (what Steerer checks against), so resumed and fresh shards agree.
    meta = json.loads(run.file("metadata.json").read_text())
    write_chunk(run, stage, k, n, df, {**{key: meta.get(key) for key in ("model", "quant", "dtype")},
                                       "engine": "hf", "config_hash": run.hash, "gpu": _gpu_name()})


def run_steer_select(cfg: Config, run: RunDir, shard: tuple[int, int]) -> None:
    """Worker round 1: this shard's items for the HF baseline (all sets) and every selection setting."""
    _worker(cfg, run, shard, SELECT_STAGE)


def run_steer_report(cfg: Config, run: RunDir, shard: tuple[int, int]) -> None:
    """Worker round 2: this shard's reporting-set items at the selected settings (needs selected.json)."""
    _worker(cfg, run, shard, REPORT_STAGE)


def merge_steer_select(cfg: Config, run: RunDir, n: int) -> None:
    """Launcher: merge round 1 and run the selection (writes selected.json for round 2)."""
    _finish_select(cfg, run, _context(cfg, run), _typed(merge_chunks(run, SELECT_STAGE, n)))


def merge_steer_report(cfg: Config, run: RunDir, n: int) -> None:
    """Launcher: merge round 2 with round 1 into steering/results.parquet and mark steer done.

    Refuses when the round-2 settings differ from the current selection (shards from an older selection).
    """
    report = _typed(merge_chunks(run, REPORT_STAGE, n))
    doc = json.loads(run.file("steering/selected.json").read_text())
    want = {v["setting_id"] for v in doc["settings"].values() if v is not None}
    if doc["sets"]["report_pool"] + doc["sets"]["report_test"] == 0:
        want = set()  # no reporting items, so no reporting rows
    got = set(report.setting_id)
    if got != want:
        raise ShardError(f"{REPORT_STAGE}: shard settings do not match selected.json: missing "
                         f"{sorted(want - got)}, unexpected {sorted(got - want)}; re-run with --force")
    _finish_report(run, report)


def _stage_upstream(run: RunDir, stage: str) -> str:
    # Round 2 also depends on the selection made from round 1.
    return upstream_fingerprint(run, ("steering/selected.json",) if stage == REPORT_STAGE else ())


def prepare_steer_round(stage: str):
    """Launcher step before a round: drop that round's shard chunks if upstream outputs changed since."""
    def prepare(cfg: Config, run: RunDir) -> None:
        marker = run.path / "shards" / stage / "upstream.json"
        current = {"config_hash": run.hash, "upstream": _stage_upstream(run, stage)}
        if marker.exists() and json.loads(marker.read_text()) != current:
            clear_chunks(run, stage)
        _write_json_atomic(marker, current)
    return prepare


def clear_steer(run: RunDir) -> None:
    """--force: drop every steering chunk and output, unsharded and sharded."""
    for d in (run.path / "steering", run.path / "shards" / SELECT_STAGE, run.path / "shards" / REPORT_STAGE):
        shutil.rmtree(d, ignore_errors=True)
