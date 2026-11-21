"""Evaluate stage: repetition stability, steering metrics before/after, success verdicts (spec 8.4-8.5)."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import torch

from .config import BOOTSTRAP, SAMPLING, Config, rng
from .metrics import (BootResult, gold_accuracy, group_bootstrap_diff, position_consistency,
                      preference_fairness, repetition_stability)
from .model import load_model
from .probe import _json_safe, primary_layer
from .runs import RunDir
from .sweep import DATASETS, REFERENCE, _evaluate, _mean_metric, fold_steerer, prefix_cache
from .targets import compute_targets

TABLE_COLUMNS = ["dataset", "direction", "seed", "mode", "condition", "layer", "alpha", "mean_p", "mean_abs_p",
                 "mean_abs_c", "mean_abs_d", "pc", "pf", "pf_cond", "accuracy", "ceiling_accuracy", "label_mass", "rs", "n_items"]


def sample_choices(logits: torch.Tensor, token_x: int, token_y: int, n: int, temperature: float,
                   gen: np.random.Generator) -> np.ndarray:
    """n first-token samples from the full-vocab softmax at `temperature`: 0 = X, 1 = Y, 2 = other."""
    probs = torch.softmax(logits.double() / temperature, dim=-1).numpy()
    tokens = gen.choice(len(probs), size=n, p=probs / probs.sum())
    return np.where(tokens == token_x, 0, np.where(tokens == token_y, 1, 2))


def steering_metrics(rows: pd.DataFrame, items: pd.DataFrame) -> dict:
    """Spec 8.4 metrics of (item, run) logit rows; p recomputed with no label-mass drops."""
    rows = rows.sort_values(["item_id", "run"])
    items = items[items.item_id.isin(rows.item_id)]
    tg = compute_targets(rows[["item_id", "run", "logit_x", "logit_y", "label_mass"]], items, min_label_mass=0.0)
    pf = preference_fairness(tg.d1, tg.d2)
    gold = items.set_index("item_id").gold.loc[rows.item_id].to_numpy()
    # |c| and |d| expose margin compression: a steer that shrinks every margin lowers |p| without debiasing.
    return {"mean_p": float(tg.p.mean()), "mean_abs_p": float(tg.p.abs().mean()),
            "mean_abs_c": float(tg.abs_c.mean()), "mean_abs_d": float(((tg.d1.abs() + tg.d2.abs()) / 2).mean()),
            "pc": position_consistency(tg.d1, tg.d2), "pf": pf["pf"], "pf_cond": pf["pf_cond"],
            "accuracy": gold_accuracy(rows.logit_x, rows.logit_y, gold),
            "ceiling_accuracy": float(tg.debiased_correct.mean()), "label_mass": float(rows.label_mass.mean())}


def success_verdict(dataset: str, steered: dict, unsteered: dict, random_best: dict | None,
                    delta_acc: BootResult, cfg: Config) -> dict:
    """Spec 8.5 checks; accuracy checks apply to RewardBench only (None elsewhere)."""
    pc_gain = steered["pc"] - unsteered["pc"]
    abs_p_drop = unsteered["mean_abs_p"] - steered["mean_abs_p"]
    beats_random = None
    if random_best is not None:
        beats_random = bool(pc_gain > random_best["pc"] - unsteered["pc"]
                            and abs_p_drop > unsteered["mean_abs_p"] - random_best["mean_abs_p"])
    rb = dataset == "rewardbench"
    v = {"pc_up": bool(pc_gain > 0), "abs_p_down": bool(abs_p_drop > 0), "beats_random": beats_random,
         "noninferior": bool(delta_acc.lo > -cfg.eval.noninferiority_pp / 100) if rb else None,
         "acc_gain": bool(delta_acc.mean > 0) if rb else None,
         "label_mass_ok": bool(steered["label_mass"] >= cfg.eval.label_mass_ratio * unsteered["label_mass"])}
    checks = [v[k] for k in ("pc_up", "abs_p_down", "beats_random", "noninferior", "label_mass_ok")]
    v["success"] = all(c for c in checks if c is not None)
    return v


def _load_selected(run: RunDir) -> dict:
    """(dataset, direction, seed, mode) -> {"layer", "alpha", "infeasible"}."""
    raw = json.loads((run.path / "steering" / "selected.json").read_text())
    out = {}
    for key, v in raw.items():
        dataset, direction, seed, mode = key.split("|")
        out[(dataset, direction, int(seed), mode)] = v
    return out


def _sample_rs(cfg: Config, run: RunDir, selected: dict) -> tuple[dict, dict]:
    """Sampled choices per (dataset, item_id, run): unsteered for every non-dropped row, and per
    selected non-random alpha != 0 setting for reporting-fold rows (fold-k directions, as in the sweep)."""
    model, tokenizer, meta = load_model(cfg.model)
    run.check_precision(meta.as_dict())
    items_by_id = pd.read_parquet(run.file("items.parquet")).set_index("item_id", drop=False)
    primary = primary_layer(cfg, run)
    gens = rng(cfg, SAMPLING).spawn(len(DATASETS))
    n, temp = cfg.eval.rs_samples, cfg.eval.rs_temperature
    unsteered, steered = {}, {}
    for dataset in DATASETS:
        table_path = run.path / "probes" / dataset / "table.parquet"
        if not table_path.exists():
            continue
        t, gen = pd.read_parquet(table_path), gens[DATASETS.index(dataset)]
        settings = [(d, s, m, int(v["layer"]), float(v["alpha"])) for (ds, d, s, m), v in sorted(selected.items())
                    if ds == dataset and d != "random" and v["alpha"] != 0]
        for k in sorted(t.fold.unique()):
            resolved = [] if k in cfg.steer.selection_folds else settings
            fs = fold_steerer(cfg, run, dataset, t, k, resolved, primary) if resolved else None
            test = fs.test if fs else t[t.fold == k].sort_values("row")  # fs.delta indexes fs.test rows
            for i, row in enumerate(test.itertuples(index=False)):
                item = items_by_id.loc[row.item_id]
                tx, ty = int(item.token_x), int(item.token_y)
                cache = prefix_cache(cfg, model, tokenizer, item, int(row.run))
                key = (dataset, row.item_id, int(row.run))
                unsteered[key] = sample_choices(cache.final_logits(model, None, None), tx, ty, n, temp, gen)
                for setting in resolved:
                    logits = cache.final_logits(model, setting[3], fs.delta(i, *setting))
                    steered.setdefault((dataset, *setting[:3]), {})[key] = sample_choices(
                        logits, tx, ty, n, temp, gen)
    return unsteered, steered


def _rs(choices: dict, keys) -> float:
    keys = list(keys)
    return repetition_stability(np.stack([choices[k] for k in keys])) if keys else float("nan")


def run_evaluate(cfg: Config, run: RunDir) -> None:
    gate = json.loads((run.path / "probes" / "gate.json").read_text())
    exploratory = not (bool(gate.get("passed")) and not gate.get("skipped"))
    selected = _load_selected(run)
    results = pd.read_parquet(run.file("steering/results.parquet"))
    targets = pd.read_parquet(run.file("targets.parquet"))
    items = pd.read_parquet(run.file("items.parquet"))

    unsteered_choices, steered_choices = _sample_rs(cfg, run, selected)
    rs_out = {ds: {"rs": _rs(unsteered_choices, [k for k in unsteered_choices if k[0] == ds]),
                   "n": sum(k[0] == ds for k in unsteered_choices)}
              for ds in DATASETS if any(k[0] == ds for k in unsteered_choices)}
    run.file("evaluate/rs.json").write_text(json.dumps(_json_safe(rs_out), indent=2))

    kept = targets.item_id[~targets.dropped]
    rep = results[~results.fold.isin(cfg.steer.selection_folds) & results.item_id.isin(kept)]
    table, verdicts = [], {}
    for dataset in sorted({key[0] for key in selected}):
        rd = rep[rep.dataset == dataset]
        ref_rows = rd[rd.direction == REFERENCE["direction"]].sort_values(["item_id", "run"])
        if ref_rows.empty:
            raise ValueError(f"{dataset}: no alpha=0 reference rows on reporting folds")
        ds_items = items[items.item_id.isin(ref_rows.item_id)]
        ref_keys = [(dataset, i, int(r)) for i, r in zip(ref_rows.item_id, ref_rows.run)]
        before = steering_metrics(ref_rows, ds_items)
        rs_before = _rs(unsteered_choices, ref_keys)
        ref_eval = _evaluate(ref_rows, ds_items)
        n_items = int(ref_rows.item_id.nunique())

        after, rs_after = {}, {}
        for key, v in sorted(selected.items()):
            if key[0] != dataset:
                continue
            _, direction, seed, mode = key
            if v["alpha"] == 0:
                rows, rs_after[key] = ref_rows, rs_before
            else:
                rows = rd[(rd.direction == direction) & (rd.seed == seed) & (rd["mode"] == mode)
                          & (rd.layer == v["layer"]) & (rd.alpha == v["alpha"])].sort_values(["item_id", "run"])
                if list(zip(rows.item_id, rows.run)) != list(zip(ref_rows.item_id, ref_rows.run)):
                    raise ValueError(f"{key}: steered rows do not match the reference on reporting folds")
                choices = steered_choices.get((dataset, direction, seed, mode))  # None for random
                rs_after[key] = _rs(choices, ref_keys) if choices else float("nan")
            after[key] = (rows, steering_metrics(rows, ds_items))
            table.append({"dataset": dataset, "direction": direction, "seed": seed, "mode": mode,
                          "condition": "unsteered", "layer": REFERENCE["layer"], "alpha": REFERENCE["alpha"],
                          **before, "rs": rs_before, "n_items": n_items})
            table.append({"dataset": dataset, "direction": direction, "seed": seed, "mode": mode,
                          "condition": "steered", "layer": int(v["layer"]), "alpha": float(v["alpha"]),
                          **after[key][1], "rs": rs_after[key], "n_items": n_items})

        randoms = [m for key, (_, m) in after.items() if key[1] == "random"]
        random_best = ({"pc": max(m["pc"] for m in randoms), "mean_abs_p": min(m["mean_abs_p"] for m in randoms)}
                       if randoms else None)
        for key, (rows, m) in after.items():
            if key[1] == "random":
                continue
            ev = _evaluate(rows, ds_items)
            delta_acc = group_bootstrap_diff(_mean_metric, ev.correct, ref_eval.correct,
                                             np.zeros(len(ev.correct)), ref_eval.groups, cfg.probe.n_boot,
                                             rng(cfg, BOOTSTRAP))
            v = success_verdict(dataset, m, before, random_best, delta_acc, cfg)
            verdicts["|".join(map(str, key))] = {**v, "delta_acc": delta_acc._asdict(), "exploratory": exploratory}

    pd.DataFrame(table, columns=TABLE_COLUMNS).to_parquet(run.file("evaluate/steering_table.parquet"))
    run.file("evaluate/verdicts.json").write_text(json.dumps(_json_safe(verdicts), indent=2))
    run.mark_done("evaluate")
