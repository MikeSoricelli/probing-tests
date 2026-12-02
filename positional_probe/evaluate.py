"""Evaluate stage: steering metrics before/after, success verdicts and the sampled check (spec 5.3, 8.5).

CPU only: it reads the readouts that extract and the steering sweep already wrote; no model is loaded.
"""
from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd

from .config import BOOTSTRAP, Config, rng
from .metrics import BootResult, paired_bootstrap, preference_fairness, repetition_stability
from .runs import RunDir
from .targets import add_run_d

BASELINE_ID = "hf-unsteered"
REPORT_SETS = ("report_pool", "report_test")
METRIC_KEYS = ("pc", "positive_rate", "pf", "pf_cond", "accuracy", "ceiling_accuracy", "label_mass",
               "mean_reasoning_tokens", "hit_limit_rate", "written_agreement", "n_pairs")
OFF = 2  # sampled choice code for an off-format readout (label_mass below quality.min_label_mass)


def _mean(s: pd.Series) -> float:
    s = pd.to_numeric(s, errors="coerce").astype(float)
    return float(s.mean()) if s.notna().any() else float("nan")


def pair_frame(rows: pd.DataFrame, targets: pd.DataFrame, items: pd.DataFrame) -> pd.DataFrame:
    """One row per pair (index item_id, sorted): steered d1, d2, per-pair consistency, positive share
    and accuracy. Positive labels use the reference sign(c) of the UNSTEERED targets (spec 6, 8.5)."""
    wide = add_run_d(rows).pivot(index="item_id", columns="run", values="d").sort_index()
    if list(wide.columns) != [1, 2] or wide.isna().any().any():
        raise ValueError("every item needs exactly run 1 and run 2")
    t = targets.set_index("item_id")
    missing = [i for i in wide.index if i not in t.index]
    if missing:
        raise ValueError(f"items without unsteered targets: {missing[:3]}")
    gold = items.set_index("item_id").gold.reindex(wide.index).to_numpy()
    d1, d2 = wide[1].to_numpy(), wide[2].to_numpy()
    ref_x = (t.c.reindex(wide.index) > 0).to_numpy()
    x1, x2 = d1 > 0, d2 < 0  # run 1 shows X first, run 2 shows Y first
    has_gold = np.isin(gold, ["X", "Y"])
    right = np.column_stack([np.where(x1, "X", "Y") == gold, np.where(x2, "X", "Y") == gold]).mean(axis=1)
    return pd.DataFrame({"d1": d1, "d2": d2, "consistent": (np.sign(d1) * np.sign(d2) < 0).astype(float),
                         "positive": ((x1 != ref_x).astype(float) + (x2 != ref_x)) / 2,
                         "correct": np.where(has_gold, right, np.nan),
                         "c_gold": t.c_gold.reindex(wide.index).to_numpy()}, index=wide.index)


def steering_metrics(rows: pd.DataFrame, targets: pd.DataFrame, items: pd.DataFrame) -> dict:
    """Spec 8.5 metrics of one setting's (item, run) rows over a pair set. `targets` are the unsteered
    per-pair targets (c); accuracy skips pairs with no gold; ceiling_accuracy = mean(c_gold > 0)."""
    f = pair_frame(rows, targets, items)
    pf = preference_fairness(f.d1, f.d2)
    gold = f.correct.notna()
    return {"pc": float(f.consistent.mean()), "positive_rate": float(f.positive.mean()),
            "pf": pf["pf"], "pf_cond": pf["pf_cond"],
            "accuracy": float(f.correct[gold].mean()) if gold.any() else float("nan"),
            "ceiling_accuracy": float((f.c_gold[gold] > 0).mean()) if gold.any() else float("nan"),
            "label_mass": _mean(rows.label_mass), "mean_reasoning_tokens": _mean(rows.reasoning_tokens),
            "hit_limit_rate": _mean(rows.hit_limit), "written_agreement": _mean(rows.written_agrees),
            "n_pairs": int(len(f))}


def _boot_dict(b: BootResult) -> dict:
    return {"mean": b.mean, "lo": b.lo, "hi": b.hi, "n_valid": b.n_valid}


def boot_deltas(a: pd.DataFrame, b: pd.DataFrame, cfg: Config, gen) -> dict:
    """Paired bootstrap over pairs of (a - b) for PC, positive rate and accuracy; `a`, `b` are pair frames."""
    if not a.index.equals(b.index):
        raise ValueError("paired comparison needs the same pairs in both arms")
    out = {k: paired_bootstrap(np.mean, a[k].to_numpy(), b[k].to_numpy(), cfg.probe.n_boot, gen)
           for k in ("consistent", "positive")}
    has_gold = a.correct.notna().to_numpy()
    acc = paired_bootstrap(np.mean, a.correct.to_numpy()[has_gold], b.correct.to_numpy()[has_gold],
                           cfg.probe.n_boot, gen)
    return {"pc": out["consistent"], "positive": out["positive"], "accuracy": acc}


def success_verdict(steered: dict, unsteered: dict, best_random: dict | None, boot: dict, cfg: Config) -> dict:
    """Spec 8.5 checks on the pool reporting set. `steered`/`unsteered`/`best_random` are steering_metrics
    dicts; `boot` holds BootResults of differences: vs_unsteered {pc, positive, accuracy} (steered - unsteered)
    and vs_random {pc, positive} (steered - best random), the latter absent when there is no random control."""
    e = cfg.eval
    vs_u, vs_r = boot["vs_unsteered"], boot.get("vs_random")
    has_random = best_random is not None and vs_r is not None
    v = {"pc_up": bool(vs_u["pc"].lo > 0), "positive_down": bool(vs_u["positive"].hi < 0),
         "beats_random_pc": bool(has_random and vs_r["pc"].lo > 0),
         "beats_random_pos": bool(has_random and vs_r["positive"].hi < 0),
         "noninferior": bool(vs_u["accuracy"].lo >= -e.noninferiority_pp / 100),  # NaN (no gold) fails
         "label_mass_ok": bool(steered["label_mass"] >= e.label_mass_ratio * unsteered["label_mass"]),
         "reasoning_ok": bool(steered["mean_reasoning_tokens"] >= e.min_reasoning_ratio * unsteered["mean_reasoning_tokens"]
                              and steered["hit_limit_rate"] <= unsteered["hit_limit_rate"] + e.max_hit_limit_pp / 100 + 1e-12)}
    v["success"] = all(v.values())
    if not has_random:
        v["reason"] = "no feasible random control"
    return v


# ---------------------------------------------------------------- sampled check (spec 5.3)

def sampled_choices(logits: pd.DataFrame, min_label_mass: float) -> pd.DataFrame:
    """Readout choice per (item, run) and sampled-j row: 0 = X, 1 = Y, 2 = off-format (label_mass below the
    quality threshold). Columns are the sample indices; rows missing a sample are dropped."""
    s = logits[logits.setting.astype(str).str.startswith("sampled-")]
    code = np.where(s.label_mass < min_label_mass, OFF, np.where(s.logit_x > s.logit_y, 0, 1))
    wide = s.assign(code=code, j=s.setting.str.split("-").str[1].astype(int)).pivot(
        index=["item_id", "run"], columns="j", values="code")
    return wide.dropna().astype(int)


def _majority(row: np.ndarray) -> int | None:
    vals, counts = np.unique(row, return_counts=True)
    top = counts.argmax()
    return int(vals[top]) if counts[top] > len(row) / 2 else None


def sampled_check(logits: pd.DataFrame, targets: pd.DataFrame, min_label_mass: float) -> dict:
    """RS (Shi et al.; off-format is its own choice) over sampled (item, run) rows, and `majority_flip_share`:
    among sampled pairs whose greedy labels are positive, the fraction whose majority-vote verdicts also
    differ between the orders (both majorities must be X or Y)."""
    wide = sampled_choices(logits, min_label_mass)
    if wide.empty:
        return {"rs": None, "n_rows": 0, "off_format_rate": None, "majority_flip_share": None,
                "n_greedy_positive": 0, "k": 0}
    t = targets.set_index("item_id")
    maj = {k: _majority(r) for k, r in zip(wide.index, wide.to_numpy())}
    pos = t[t.y1 | t.y2].index if "y1" in t else []
    flips = []
    for item in sorted(set(pos) & {i for i, _ in wide.index}):
        m1, m2 = maj.get((item, 1)), maj.get((item, 2))
        if m1 is None or m2 is None:
            continue  # a run missing its samples is not a sampled pair
        flips.append(m1 != m2 and m1 != OFF and m2 != OFF)
    return {"rs": repetition_stability(wide.to_numpy()), "n_rows": int(len(wide)), "k": int(wide.shape[1]),
            "off_format_rate": float((wide.to_numpy() == OFF).mean()),
            "majority_flip_share": float(np.mean(flips)) if flips else None, "n_greedy_positive": len(flips)}


def vllm_hf_agreement(cfg: Config, logits: pd.DataFrame, results: pd.DataFrame) -> float | None:
    """Fraction of (item, run) on the steering sets where the vLLM unsteered readout argmax equals the HF
    hf-unsteered one; None unless generate.engine is vllm."""
    if cfg.generate.engine != "vllm":
        return None
    hf = results[results.setting_id == BASELINE_ID].drop_duplicates(["item_id", "run"])
    v = logits[logits.setting == "unsteered"].drop_duplicates(["item_id", "run"])
    both = hf.merge(v, on=["item_id", "run"], suffixes=("_hf", "_vllm"))
    if both.empty:
        return None
    return float(((both.logit_x_hf > both.logit_y_hf) == (both.logit_x_vllm > both.logit_y_vllm)).mean())


# ---------------------------------------------------------------- stage

def _clean(v):
    """Strict-JSON copy: NaN/inf -> None, numpy scalars -> Python, tuples/BootResults -> dicts/lists."""
    if isinstance(v, BootResult):
        return _clean(_boot_dict(v))
    if isinstance(v, dict):
        return {str(k): _clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_clean(x) for x in v]
    if isinstance(v, np.generic):
        v = v.item()
    if isinstance(v, float) and not math.isfinite(v):
        return None
    return v


def _read_selected(run: RunDir) -> tuple[dict, int | None]:
    doc = json.loads(run.file("steering/selected.json").read_text())
    sel = {}
    for k, v in doc["settings"].items():
        d, seed, mode = k.split("|")
        sel[(d, int(seed), mode)] = v
    return sel, doc.get("best_random")


def run_evaluate(cfg: Config, run: RunDir) -> None:
    results = pd.read_parquet(run.file("steering/results.parquet"))
    targets = pd.read_parquet(run.file("targets.parquet"))
    items = pd.read_parquet(run.file("items.parquet"))
    logits = pd.read_parquet(run.file("logits.parquet"))
    gate_passed = bool(json.loads(run.file("probes/gate.json").read_text())["passed"])
    selected, best_seed = _read_selected(run)
    gen = rng(cfg, BOOTSTRAP)
    kept = targets[~targets.dropped.astype(bool)]

    settings = {BASELINE_ID: {"direction": "none", "seed": -1, "mode": "none", "layer": -1, "alpha": 0.0}}
    for (d, seed, mode), v in selected.items():
        if v is not None:
            settings[v["setting_id"]] = {"direction": d, "seed": seed, "mode": mode,
                                         "layer": v["layer"], "alpha": v["alpha"]}

    frames, table = {}, []
    for s in REPORT_SETS:
        in_set = results[results.set == s]
        ids = set(in_set.item_id)
        tg = kept[kept.item_id.isin(ids)]
        for sid, meta in settings.items():
            rows = in_set[(in_set.setting_id == sid) & in_set.item_id.isin(set(tg.item_id))]
            if rows.empty:
                continue
            frames[(s, sid)] = pair_frame(rows, tg, items)
            table.append({"set": s, "setting_id": sid, **meta, **steering_metrics(rows, tg, items)})
    table = pd.DataFrame(table, columns=["set", "setting_id", "direction", "seed", "mode", "layer", "alpha",
                                         *METRIC_KEYS])
    table.to_parquet(run.file("evaluate/table.parquet"), index=False)

    def row(s, sid):
        return table[(table.set == s) & (table.setting_id == sid)].iloc[0][list(METRIC_KEYS)].to_dict()

    rand = selected.get(("random", best_seed, "fixed")) if best_seed is not None else None
    verdicts = {}
    for (d, seed, mode), v in selected.items():
        if d == "random":
            continue
        key = f"{d}|{seed}|{mode}"
        if v is None:
            verdicts[key] = {"success": False, "reason": "infeasible", "exploratory": not gate_passed}
            continue
        sid = v["setting_id"]
        entry = {"setting_id": sid, "layer": v["layer"], "alpha": v["alpha"]}
        pool = ("report_pool", sid)
        base = ("report_pool", BASELINE_ID)
        boot = {"vs_unsteered": boot_deltas(frames[pool], frames[base], cfg, gen)}
        use_random = rand is not None and ("report_pool", rand["setting_id"]) in frames
        if use_random:
            r = boot_deltas(frames[pool], frames[("report_pool", rand["setting_id"])], cfg, gen)
            boot["vs_random"] = {"pc": r["pc"], "positive": r["positive"]}
        entry.update(success_verdict(row("report_pool", sid), row("report_pool", BASELINE_ID),
                                     row("report_pool", rand["setting_id"]) if use_random else None, boot, cfg))
        entry["delta_vs_unsteered"] = boot["vs_unsteered"]
        if use_random:
            entry["delta_vs_random"] = boot["vs_random"]
        # JudgeBench is reported alongside; accuracy is not required there.
        if ("report_test", sid) in frames and ("report_test", BASELINE_ID) in frames:
            entry["report_test"] = {"steered": row("report_test", sid), "unsteered": row("report_test", BASELINE_ID),
                                    "delta_vs_unsteered": boot_deltas(frames[("report_test", sid)],
                                                                      frames[("report_test", BASELINE_ID)], cfg, gen)}
        entry["exploratory"] = not gate_passed
        verdicts[key] = entry

    doc = {"gate_passed": gate_passed, "exploratory": not gate_passed, "best_random": best_seed,
           "verdicts": verdicts, "sampled_check": sampled_check(logits, targets, cfg.quality.min_label_mass),
           "vllm_hf_agreement": vllm_hf_agreement(cfg, logits, results)}
    run.file("evaluate/verdicts.json").write_text(json.dumps(_clean(doc), indent=2, allow_nan=False))
    run.mark_done("evaluate")
