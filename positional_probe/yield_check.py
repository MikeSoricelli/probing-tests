"""Phase-1 yield check: stop and reserve rules from a small source-stratified sample (spec section 10)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from positional_probe.config import QualityCfg, YieldCfg
from positional_probe.targets import QUALITY_REASONS, budget_breaches

# d1/d2 are signed per-order verdicts and abs_c is |reference margin|: with the labels they reveal PC.
LABEL_COLUMNS = ("y1", "y2", "slot", "consistent", "c", "c_gold", "p", "d1", "d2", "abs_c")
LABEL_DROPS = ("near_tie",)  # drop reasons decided by |c|, i.e. by the labels
STOP_REASONS = ("final_verdict", "limit", "eos")


def mask_test_labels(targets: pd.DataFrame) -> pd.DataFrame:
    """Null every label-bearing column for role "test", so JudgeBench labels are never shown at this stage.

    Label-derived drops (near_tie) of test rows become "kept"; quality drops (label_mass, tie, too_long) stay.
    """
    out = targets.copy()
    test = (out["role"] == "test").to_numpy()
    for col in ("y1", "y2", "consistent"):
        out[col] = out[col].astype("boolean")
    for col in ("c", "c_gold", "p", "d1", "d2", "abs_c"):
        out[col] = out[col].astype(float)
    label_drop = test & out["drop_reason"].isin(LABEL_DROPS).to_numpy()
    out["drop_reason"] = out["drop_reason"].astype(object)
    out.loc[label_drop, "drop_reason"] = None
    out.loc[label_drop, "dropped"] = False
    out["slot"] = out["slot"].astype(object)
    for col in LABEL_COLUMNS:
        out.loc[test, col] = pd.NA if col in ("y1", "y2", "consistent") else (None if col == "slot" else np.nan)
    return out


def _mean(s: pd.Series) -> float:
    s = s.dropna()
    return float(s.astype(float).mean()) if len(s) else float("nan")


def _rate(mask: pd.Series, n: int) -> float:
    return float(mask.sum() / n) if n else float("nan")


def _run_quality(sub_t: pd.DataFrame, sub_l: pd.DataFrame) -> dict:
    """Quality and format metrics of one source. near_tie is a design choice, not a quality failure, and
    too_long is reported apart from the budget quantity (label_mass + tie drops)."""
    n = len(sub_t)
    gen = sub_l[sub_l["stop_reason"].notna()]  # runs that were generated (too_long rows were not)
    stops = {f"stop_{r}": _rate(gen["stop_reason"] == r, len(gen)) for r in STOP_REASONS}
    return {"label_mass": _mean(sub_l["label_mass"]),
            "quality_drop_rate": _rate(sub_t["drop_reason"].isin(QUALITY_REASONS), n),
            "too_long_rate": _rate(sub_t["drop_reason"] == "too_long", n),
            "mean_reasoning_tokens": _mean(sub_l["reasoning_tokens"]),
            "hit_limit_rate": _mean(sub_l["hit_limit"]), **stops,
            "written_verdict_share": _rate(gen["written_verdict"].notna(), len(gen)),
            "written_agreement": _mean(gen["written_agrees"])}  # over runs with a written verdict


def yield_summary(targets: pd.DataFrame, logits: pd.DataFrame, items: pd.DataFrame | None,
                  pool_sizes: dict[str, int], ycfg: YieldCfg, quality: QualityCfg,
                  slot_min: int = 30) -> dict:
    """Per-source pool metrics, JudgeBench quality, projected positives, stop reasons and reserve flag.

    `items` is accepted for interface symmetry; roles and datasets come from `targets`. `slot_min` is
    cfg.steer.slot_min, the reserve threshold for the smaller slot group.
    """
    lg = logits[logits["setting"] == "unsteered"] if "setting" in logits else logits
    lg = lg.merge(targets[["item_id", "dataset", "role"]], on="item_id", how="inner")
    pool_t, test_t = targets[targets["role"] == "pool"], targets[targets["role"] == "test"]
    warnings: list[str] = []
    per_source: dict[str, dict] = {}
    proj = {"all": 0.0, "primacy": 0.0, "recency": 0.0}
    for fam in sorted(pool_t["dataset"].unique()):
        t = pool_t[pool_t["dataset"] == fam]
        kept = t[~t["dropped"].astype(bool)]
        y = kept["y1"].astype(bool) | kept["y2"].astype(bool)
        pos = kept[y]
        n_pos, n_kept = len(pos), len(kept)
        n_prim = int((pos["slot"] == "primacy").sum())
        per_source[fam] = {
            **_run_quality(t, lg[lg["dataset"] == fam]), "n_pairs": len(t), "n_kept": n_kept,
            "pc": float(kept["consistent"].astype(bool).mean()) if n_kept else float("nan"),
            "positive_rate": n_pos / n_kept if n_kept else float("nan"),
            "primacy_share": n_prim / n_pos if n_pos else float("nan")}
        if fam not in pool_sizes:
            warnings.append(f"family {fam!r} is not in pool_sizes; ignored in the projection")
            continue
        size = pool_sizes[fam]
        proj["all"] += n_pos * size / len(t)
        proj["primacy"] += n_prim * size / len(t)
        proj["recency"] += (n_pos - n_prim) * size / len(t)
    projected, slot_projected = proj["all"], min(proj["primacy"], proj["recency"])

    test_quality = _run_quality(test_t, lg[lg["role"] == "test"])
    stops: list[str] = []
    for name, mass in (("pool", _mean(lg[lg["role"] == "pool"]["label_mass"])),
                       ("judgebench", test_quality["label_mass"])):
        if mass < quality.min_label_mass:
            stops.append(f"{name} mean label mass {mass:.3f} < {quality.min_label_mass}")
    for dataset, rate, reason in budget_breaches(targets, quality.drop_budget):
        stops.append(f"{dataset} drop rate {rate:.2f} > {quality.drop_budget} ({reason})")
    if projected < ycfg.min_positives:
        stops.append(f"projected positives {round(projected)} < {ycfg.min_positives}")
    return {"per_source": per_source, "test_quality": test_quality,
            "projected_positives": projected, "projected_slot_min": slot_projected,
            "stop_reasons": stops, "warnings": warnings,
            "reserve_triggered": bool(projected < ycfg.reserve_positives or slot_projected < slot_min)}


def _fmt(v) -> str:
    return "n/a" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.3f}" if isinstance(v, float) else str(v)


def yield_markdown(summary: dict) -> str:
    cols = ["label_mass", "quality_drop_rate", "too_long_rate", "pc", "positive_rate", "primacy_share",
            "mean_reasoning_tokens", "hit_limit_rate"]
    fmt_cols = [f"stop_{r}" for r in STOP_REASONS] + ["written_verdict_share", "written_agreement"]
    lines = ["# Yield check", "", "## Pool sources", "",
             "quality_drop_rate (label_mass + tie) is the budget quantity; too_long is reported apart.", "",
             "| source | pairs | " + " | ".join(cols) + " |", "|---|---|" + "---|" * len(cols)]
    for fam, m in summary["per_source"].items():
        lines.append(f"| {fam} | {m['n_pairs']} | " + " | ".join(_fmt(m[c]) for c in cols) + " |")
    lines += ["", "## Format (unsteered runs that were generated)", "",
              "stop_* are shares of why generation stopped; written_verdict_share is the share of runs with a "
              "parseable written verdict, written_agreement its agreement with the readout argmax.", "",
              "| source | " + " | ".join(fmt_cols) + " |", "|---|" + "---|" * len(fmt_cols)]
    for fam, m in summary["per_source"].items():
        lines.append(f"| {fam} | " + " | ".join(_fmt(m[c]) for c in fmt_cols) + " |")
    q = summary["test_quality"]
    lines += ["", "## JudgeBench quality (no labels)", "", "| metric | value |", "|---|---|"]
    lines += [f"| {k} | {_fmt(v)} |" for k, v in q.items()]
    lines += ["", "## Projection", "",
              f"- projected positives: {round(summary['projected_positives'])}",
              f"- projected smaller slot group: {round(summary['projected_slot_min'])}",
              f"- reserve triggered: {'yes' if summary['reserve_triggered'] else 'no'}", ""]
    lines += ["## Stop reasons", ""] + ([f"- {r}" for r in summary["stop_reasons"]] or ["none"])
    if summary["warnings"]:
        lines += ["", "## Warnings", ""] + [f"- {w}" for w in summary["warnings"]]
    return "\n".join(lines) + "\n"


def write_yield(run_path: Path, summary: dict) -> Path:
    """Write yield.json and yield.md into the run folder; returns the json path."""
    path = Path(run_path) / "yield.json"
    path.write_text(json.dumps(summary, indent=2))
    (Path(run_path) / "yield.md").write_text(yield_markdown(summary))
    return path
