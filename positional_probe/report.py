"""Markdown report and figures from a v2 run folder (spec 11). CPU only: no torch or transformers import.

Every section reads its own files and degrades to a one-line "not available" note when they are absent.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

from .targets import add_run_d, budget_breaches, eps_sensitivity  # noqa: E402

DROP_REASONS = ("near_tie", "tie", "label_mass", "too_long")
OKABE_ITO = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#000000")
DEBUG_MODEL = re.compile(r"(?<![\d.])3B\b|Llama-3\.2", re.IGNORECASE)
VLLM_NOTE = ("Generation engine is vLLM: the positive-rate reference and the ceiling come from the vLLM "
             "readouts, while steering before/after uses the HF baseline (`hf-unsteered`).")
DEFAULT_BUDGET = 0.05


# ---------------------------------------------------------------- helpers

def _fmt(v) -> str:
    if v is None or v is pd.NA or (isinstance(v, (float, np.floating)) and np.isnan(v)):
        return "-"
    if isinstance(v, (bool, np.bool_)):
        return "yes" if v else "no"
    if isinstance(v, (float, np.floating)):
        return f"{v:.3f}"
    return str(v)


def md_table(df: pd.DataFrame) -> str:
    """Tiny markdown table (avoids a tabulate dependency)."""
    def esc(v) -> str:
        return v.replace("|", "\\|")  # a literal pipe would split the cell

    cols = list(df.columns)
    lines = ["| " + " | ".join(esc(str(c)) for c in cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    lines += ["| " + " | ".join(esc(_fmt(v)) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


def _read_parquet(path: Path) -> pd.DataFrame | None:
    return pd.read_parquet(path) if path.exists() else None


def _read_json(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def _unavailable(*names: str) -> str:
    return f"_not available: {', '.join(names)} missing_"


def _save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def _boot(b) -> str:
    """'mean [lo, hi]' of a bootstrap dict (None-safe)."""
    if not b or b.get("mean") is None:
        return "-"
    lo, hi = b.get("lo"), b.get("hi")
    return f"{b['mean']:.3f} [{_fmt(lo)}, {_fmt(hi)}]"


def _metric(d, key) -> float:
    v = (d or {}).get(key)
    return float("nan") if v is None else v


def _load_config(run: Path) -> dict:
    """config.yaml as a dict (the file holds a `yield_` key, so it is not fed to load_config)."""
    path = run / "config.yaml"
    return (yaml.safe_load(path.read_text()) or {}) if path.exists() else {}


def _model_name(run: Path, cfg: dict) -> str:
    name = (cfg.get("model") or {}).get("name")
    if name:
        return str(name)
    meta = _read_json(run / "metadata.json") or {}
    return str(meta.get("model", ""))


# ---------------------------------------------------------------- figures

def fig_auroc_sweep(sweep: dict, out: Path) -> None:
    """AUROC by layer, one line per position; B1/B2 as horizontal references; the last layer is post-final-norm."""
    cells = pd.DataFrame(sweep["cells"])
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for i, (pos, c) in enumerate(cells.groupby("position", sort=True)):
        c = c.sort_values("layer")
        ax.plot(c.layer, c.auroc, marker="o", color=OKABE_ITO[i % len(OKABE_ITO)], label=f"position {pos}")
        post = c[c.post_final_norm.astype(bool)]
        ax.scatter(post.layer, post.auroc, s=140, facecolors="none", edgecolors="black", zorder=3,
                   label="last layer (post-final-norm)" if i == 0 else None)
    for j, name in enumerate(("b1", "b2")):
        if sweep.get(name) and sweep[name].get("auroc") is not None:
            ax.axhline(sweep[name]["auroc"], ls="--", color=OKABE_ITO[4 + j], label=name.upper())
    ax.set_xlabel("layer")
    ax.set_ylabel("pool OOF AUROC (position-driven run)")
    ax.legend(fontsize=8)
    _save(fig, out)


def fig_learning_curve(curve: list[dict], out: Path) -> None:
    c = pd.DataFrame(curve).sort_values("n_pos_rows")
    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    ax.plot(c.n_pos_rows, c.pool_oof_auroc, marker="o", color=OKABE_ITO[0], label="pool OOF")
    ax.plot(c.n_pos_rows, c.judgebench_auroc, marker="s", color=OKABE_ITO[1], label="JudgeBench")
    ax.axhline(0.5, color="grey", lw=0.5)
    ax.set_xlabel("positive rows in training subsample")
    ax.set_ylabel("AUROC")
    ax.legend(fontsize=8)
    _save(fig, out)


def _selection_pc(run: Path) -> pd.DataFrame | None:
    """PC of every selection-set setting (kept pool pairs only), with the unsteered baseline as alpha 0."""
    results, targets = _read_parquet(run / "steering" / "results.parquet"), _read_parquet(run / "targets.parquet")
    if results is None or targets is None:
        return None
    kept = set(targets.item_id[~targets.dropped.astype(bool)])
    r = add_run_d(results[(results.set == "selection") & results.item_id.isin(kept)])
    if r.empty:
        return None
    wide = r.pivot_table(index=["setting_id", "item_id"], columns="run", values="d").dropna()
    pc = (np.sign(wide[1]) * np.sign(wide[2]) < 0).groupby(level="setting_id").mean().rename("pc")
    meta = r.drop_duplicates("setting_id").set_index("setting_id")[["direction", "seed", "mode", "layer", "alpha"]]
    out = meta.join(pc).reset_index()
    base = out[out.direction == "none"]
    out = out[out.direction != "none"]
    if base.empty:
        return out
    zero = out.drop_duplicates(["direction", "seed", "mode", "layer"]).assign(alpha=0.0, pc=float(base.pc.iloc[0]))
    return pd.concat([zero, out], ignore_index=True)


def fig_alpha_curves(run: Path, out: Path) -> bool:
    """Selection-set PC vs alpha, one panel per layer, one line per direction x mode (random seeds dashed)."""
    d = _selection_pc(run)
    if d is None or d.empty:
        return False
    layers = sorted(d.layer.unique())
    fig, axes = plt.subplots(1, len(layers), figsize=(4.5 * len(layers), 3.6), squeeze=False, sharey=True)
    combos = sorted(d[["direction", "seed", "mode"]].drop_duplicates().itertuples(index=False))
    for ax, layer in zip(axes[0], layers):
        for i, (direction, seed, mode) in enumerate(combos):
            c = d[(d.layer == layer) & (d.direction == direction) & (d.seed == seed) & (d["mode"] == mode)]
            if c.empty:
                continue
            c = c.sort_values("alpha")
            ax.plot(c.alpha, c.pc, marker="o", ls="--" if direction == "random" else "-",
                    color=OKABE_ITO[i % len(OKABE_ITO)], label=f"{direction}|{seed}|{mode}")
        ax.set_title(f"layer {layer}")
        ax.set_xlabel("alpha (units of s)")
    axes[0][0].set_ylabel("PC on the selection set")
    axes[0][-1].legend(fontsize=7)
    _save(fig, out)
    return True


# ---------------------------------------------------------------- sections

def _data(run: Path, cfg: dict) -> str:
    targets, items = _read_parquet(run / "targets.parquet"), _read_parquet(run / "items.parquet")
    if targets is None:
        return _unavailable("targets.parquet")
    budget = (cfg.get("quality") or {}).get("drop_budget", DEFAULT_BUDGET)
    t = targets.assign(reason=targets.drop_reason.fillna("kept"))
    rows = []
    for ds, sub in t.groupby("dataset", sort=True):
        n_q = int(sub.reason.isin(["label_mass", "tie"]).sum())
        rows.append({"dataset": ds, "role": sub.role.iloc[0], "pairs": len(sub), "kept": int((~sub.dropped).sum()),
                     **{r: int((sub.reason == r).sum()) for r in DROP_REASONS},
                     "quality drop rate": n_q / len(sub), "budget": "BREACH" if n_q / len(sub) > budget else "ok"})
    parts = [f"Drop budget: {budget:.0%} of pairs per dataset (label_mass + tie drops).",
             md_table(pd.DataFrame(rows))]
    for ds, rate, reason in budget_breaches(targets, budget):
        parts.insert(0, f"**WARNING: {ds} drops {rate:.1%} of pairs (budget {budget:.0%}), mostly {reason}.**")
    cmp = t.assign(abs_p=t.p.abs(), status=np.where(t.dropped, "dropped", "kept"))
    if items is not None:
        length = items.set_index("item_id")[["response_x", "response_y"]].apply(lambda c: c.str.len()).sum(axis=1)
        cmp["chars"] = cmp.item_id.map(length)
    cols = [c for c in ("abs_c", "abs_p", "chars") if c in cmp]
    g = cmp.groupby(["dataset", "status"], sort=True)
    summary = g[cols].mean().join(g.size().rename("pairs")).reset_index()
    summary = summary.rename(columns={"abs_c": "mean |c|", "abs_p": "mean |p|", "chars": "mean response chars"})
    parts += ["Kept vs dropped pairs (near-tie drops have small |c| by definition; too_long pairs have no logits):",
              md_table(summary)]
    return "\n\n".join(parts)


def _labels(run: Path, cfg: dict) -> str:
    targets = _read_parquet(run / "targets.parquet")
    if targets is None:
        return _unavailable("targets.parquet")
    yield_run = (cfg.get("data") or {}).get("sample") == "yield"
    if yield_run:  # JudgeBench labels are never shown before the probe is fixed (spec 10)
        targets = targets[targets.role != "test"]
    kept = targets[~targets.dropped]
    pos = kept.y1.fillna(False).astype(bool) | kept.y2.fillna(False).astype(bool)
    rows = []
    for ds, sub in kept.groupby("dataset", sort=True):
        p = pos[sub.index]
        slots = sub.slot[p]
        n_rows = int(sub.y1.fillna(False).astype(bool).sum() + sub.y2.fillna(False).astype(bool).sum())
        rows.append({"dataset": ds, "kept pairs": len(sub), "positive pairs": int(p.sum()),
                     "positive rows": n_rows, "positive rate (rows)": n_rows / (2 * len(sub)),
                     "PC": float(sub.consistent.mean()), "primacy": int((slots == "primacy").sum()),
                     "recency": int((slots == "recency").sum())})
    parts = ["A positive row is a run whose verdict differs from the pair's reference verdict sign(c). "
             "Slot split counts positive pairs by the slot favoured in the positive run.", md_table(pd.DataFrame(rows))]
    if yield_run:
        parts.insert(0, "Yield run: JudgeBench (test) pairs are excluded, so their labels stay unseen.")
    sweep = _read_json(run / "probes" / "sweep.json")
    if sweep:
        parts.append(f"Pool positive rate used by the probe: {sweep['positive_rate']:.3f}.")
    diag = _read_json(run / "probes" / "diagnostics.json")
    if diag and diag.get("eps_sensitivity"):
        eps = pd.DataFrame(diag["eps_sensitivity"])
    else:
        grid = (cfg.get("quality") or {}).get("eps_grid", [0, 0.25, 0.5, 1])
        eps = pd.concat([eps_sensitivity(targets[targets.dataset == ds], grid).assign(dataset=ds)
                         for ds in sorted(targets.dataset.unique())], ignore_index=True)
    cols = ["dataset", "eps", "n_pairs", "n_positive_pairs", "pc"]
    parts += ["Near-tie epsilon sensitivity (pairs with |c| >= eps; quality-dropped pairs excluded):",
              md_table(eps[cols])]
    return "\n\n".join(parts)


def _sampled(run: Path) -> str:
    v = _read_json(run / "evaluate" / "verdicts.json")
    if not v or not v.get("sampled_check"):
        return _unavailable("evaluate/verdicts.json")
    s = v["sampled_check"]
    if s.get("rs") is None:
        return _unavailable("sampled readouts (no sampled rows in logits.parquet)")
    cols = ["rs", "n_rows", "k", "off_format_rate", "majority_flip_share", "n_greedy_positive"]
    return ("Repetition stability (RS) of sampled readouts, and the share of greedy-positive pairs whose "
            "majority-vote verdicts still differ between the orders.\n\n"
            + md_table(pd.DataFrame([{c: s.get(c) for c in cols}])))


def _sweep(run: Path) -> str:
    sweep = _read_json(run / "probes" / "sweep.json")
    if sweep is None:
        return _unavailable("probes/sweep.json")
    cells = pd.DataFrame(sweep["cells"])
    grid = cells.pivot(index="layer", columns="position", values="auroc").reset_index()
    grid["note"] = grid.layer.map(lambda l: "post-final-norm" if l in set(cells.layer[cells.post_final_norm]) else "")
    prim = sweep["primary"]
    fig_auroc_sweep(sweep, run / "figures" / "auroc_sweep.png")
    base = pd.DataFrame([{"baseline": n.upper(), "auroc": sweep[n]["auroc"], "pr_auc": sweep[n]["pr_auc"]}
                         for n in ("b1", "b2") if n in sweep])
    return "\n\n".join([
        f"Pool out-of-fold AUROC of the position-driven probe. Primary cell: position `{prim['position']}`, "
        f"layer {prim['layer']} (C tuned in nested CV there; in each outer fold, other cells reuse the C the "
        "primary cell chose on that fold). "
        "The last layer is read post-final-norm, so it is not comparable with the earlier residual-stream layers.",
        md_table(grid), md_table(base), "![AUROC by layer](figures/auroc_sweep.png)"])


def _gate(run: Path) -> str:
    g = _read_json(run / "probes" / "gate.json")
    if g is None:
        return _unavailable("probes/gate.json")
    parts = [f"**Gate {'PASSED' if g['passed'] else 'FAILED'}** on JudgeBench: probe AUROC minus each baseline, "
             "group bootstrap; passes iff both lower bounds are above 0.",
             md_table(pd.DataFrame([{"comparison": "probe - B1", "delta AUROC [95% CI]": _boot(g["vs_b1"]),
                                     "n_valid": g["vs_b1"].get("n_valid")},
                                    {"comparison": "probe - B2", "delta AUROC [95% CI]": _boot(g["vs_b2"]),
                                     "n_valid": g["vs_b2"].get("n_valid")}]))]
    jb = g.get("judgebench", {})
    parts += [f"JudgeBench: {g['n_rows']} rows, {g['n_positive']} positive (rate {g['positive_rate']:.3f}).",
              md_table(pd.DataFrame([{"model": k, "auroc": v["auroc"], "pr_auc": v["pr_auc"]} for k, v in jb.items()]))]
    oof = g.get("pool_oof")
    if oof:
        parts += ["Pool OOF gate (report-only, does not decide steering):",
                  md_table(pd.DataFrame([{"comparison": "probe - B1", "delta AUROC [95% CI]": _boot(oof["vs_b1"])},
                                         {"comparison": "probe - B2", "delta AUROC [95% CI]": _boot(oof["vs_b2"])}]))]
    return "\n\n".join(parts)


def _diagnostics(run: Path) -> str:
    d = _read_json(run / "probes" / "diagnostics.json")
    if d is None:
        return _unavailable("probes/diagnostics.json")
    m = d["matched"]
    parts = ["AUROC within |c| tertiles of the pool:", md_table(pd.DataFrame(d["tertiles"])),
             f"|c|-matched sample ({', '.join(f'{k}: {v} couples' for k, v in m['n_pairs'].items())}): "
             f"AUROC {_fmt(m['auroc'])}.",
             f"Shuffled-label control: AUROC {_fmt(d['shuffled']['auroc'])} (n_scored {d['shuffled']['n_scored']}).",
             f"Length-only logistic: pool OOF AUROC {_fmt(d['length_only']['pool'])}, JudgeBench "
             f"{_fmt(d['length_only']['judgebench'])} (n_scored {d['length_only']['n_scored']})."]
    if d.get("learning_curve"):
        fig_learning_curve(d["learning_curve"], run / "figures" / "learning_curve.png")
        parts += ["Learning curve (nested group subsamples of the pool):", md_table(pd.DataFrame(d["learning_curve"])),
                  "![learning curve](figures/learning_curve.png)"]
    if d.get("pca"):
        parts += ["PCA(k) probe at the primary cell:", md_table(pd.DataFrame(d["pca"]))]
    return "\n\n".join(parts)


def _generalization(run: Path) -> str:
    gen, gate = _read_json(run / "probes" / "generalization.json"), _read_json(run / "probes" / "gate.json")
    if gen is None and gate is None:
        return _unavailable("probes/generalization.json", "probes/gate.json")
    parts = []
    if gen:
        rows = [{"held-out source": ds, "n_rows": v["n_rows"], "n_positive": v["n_positive"],
                 "group overlap excluded": v["n_group_overlap_excluded"], "probe AUROC": v["probe"]["auroc"],
                 "B1 AUROC": v["b1"]["auroc"], "B2 AUROC": v["b2"]["auroc"]} for ds, v in gen.items()]
        parts += ["Leave-one-source-out on the pool (training rows sharing a group_key with the held-out source "
                  "are excluded):", md_table(pd.DataFrame(rows))]
    if gate and gate.get("per_meta_split"):
        rows = [{"JudgeBench split": sp, "n_rows": v["n_rows"], "n_positive": v["n_positive"],
                 "probe AUROC": v["probe"]["auroc"], "B1 AUROC": v["b1"]["auroc"], "B2 AUROC": v["b2"]["auroc"]}
                for sp, v in gate["per_meta_split"].items()]
        parts += ["JudgeBench by response source (final probe):", md_table(pd.DataFrame(rows))]
    return "\n\n".join(parts)


def _cosines(sel: dict) -> str:
    cos = sel.get("cosines") or {}
    scope = "pool" if "pool" in cos else next(iter(cos), None)
    if scope is None:
        return ""
    rows = [{"layer": int(layer), **c} for layer, c in sorted(cos[scope].items(), key=lambda kv: int(kv[0]))]
    fallback = sorted(k for k, v in (sel.get("fallback") or {}).items() if v)
    note = (f"Fallback to the all-runs direction (too few positives per slot) in scopes: {', '.join(fallback)}."
            if fallback else "No fallback: the slot direction was fit in every scope.")
    return "\n\n".join([f"Direction cosines (scope `{scope}`, the whole pool):", md_table(pd.DataFrame(rows)), note])


def _steering(run: Path, cfg: dict, gate_passed: bool | None) -> str:
    sel, table = _read_json(run / "steering" / "selected.json"), _read_parquet(run / "evaluate" / "table.parquet")
    ver = _read_json(run / "evaluate" / "verdicts.json")
    if sel is None and table is None and ver is None:
        return _unavailable("steering/selected.json", "evaluate/table.parquet", "evaluate/verdicts.json")
    parts = []
    if gate_passed is False:
        parts.append("> **EXPLORATORY**: the gate failed, so every steering result below is exploratory.")
    if sel:
        side = sel.get("sidedness")
        parts.append(f"Bias sidedness: **{side}**. It sets the one-sided push sign and is computed on all pool "
                     "positives, including report_pool items.")
        parts.append(_cosines(sel))
        rows = [{"setting": k, **(v or {"setting_id": "infeasible"})} for k, v in sel["settings"].items()]
        parts += ["Selected settings (highest selection-set PC among feasible ones):",
                  md_table(pd.DataFrame(rows).reindex(columns=["setting", "setting_id", "layer", "alpha", "pc"]))]
    agree = (ver or {}).get("vllm_hf_agreement")
    if agree is not None:
        parts.append(f"vLLM/HF readout agreement on the steering sets: {agree:.3f}.")
    if table is not None:
        cols = ["set", "setting_id", "pc", "positive_rate", "pf", "accuracy", "ceiling_accuracy", "label_mass",
                "mean_reasoning_tokens", "hit_limit_rate", "n_pairs"]
        parts += ["Before/after on the reporting sets (`hf-unsteered` is the before):", md_table(table[cols])]
    if fig_alpha_curves(run, run / "figures" / "alpha_curves.png"):
        parts.append("![PC vs alpha](figures/alpha_curves.png)")
    if ver and ver.get("verdicts"):
        rows = []
        for key, v in ver["verdicts"].items():
            d = v.get("delta_vs_unsteered") or {}
            rows.append({"setting": key, "success": v.get("success"), "pc_up": v.get("pc_up"),
                         "positive_down": v.get("positive_down"), "beats_random_pc": v.get("beats_random_pc"),
                         "beats_random_pos": v.get("beats_random_pos"), "noninferior": v.get("noninferior"),
                         "label_mass_ok": v.get("label_mass_ok"), "reasoning_ok": v.get("reasoning_ok"),
                         "d PC": _boot(d.get("pc")), "d positive": _boot(d.get("positive")),
                         "d accuracy": _boot(d.get("accuracy")), "reason": v.get("reason"),
                         "exploratory": v.get("exploratory")})
        parts += [f"Success verdicts on the pool reporting set (best random control: seed {ver.get('best_random')}):",
                  md_table(pd.DataFrame(rows))]
        jb = []
        for key, v in ver["verdicts"].items():
            rt = v.get("report_test")
            if rt:
                d, st, un = rt.get("delta_vs_unsteered") or {}, rt.get("steered") or {}, rt.get("unsteered") or {}
                jb.append({"setting": key, "PC": st.get("pc"), "unsteered PC": un.get("pc"),
                           "d PC": _boot(d.get("pc")), "d positive": _boot(d.get("positive")),
                           "d accuracy": _boot(d.get("accuracy")), "n_pairs": st.get("n_pairs")})
        if jb:
            parts += ["JudgeBench reporting set, reported alongside (deltas vs `hf-unsteered`; not part of the "
                      "success verdict):", md_table(pd.DataFrame(jb))]
    elif ver is None:
        parts.append(_unavailable("evaluate/verdicts.json"))
    return "\n\n".join(p for p in parts if p)


# ---------------------------------------------------------------- build

def build_report(run_path) -> Path:
    run = Path(run_path)
    cfg = _load_config(run)
    name = _model_name(run, cfg)
    gate = _read_json(run / "probes" / "gate.json")
    ver = _read_json(run / "evaluate" / "verdicts.json")
    gate_passed = (bool(gate["passed"]) if gate and "passed" in gate
                   else ver.get("gate_passed") if ver else None)
    lines = []
    if DEBUG_MODEL.search(name):
        lines += [f"> **debug run — not a finding** (model `{name}`).", ""]
    lines += [f"# Position-bias probe report: {cfg.get('name') or run.name}", "", f"Model: `{name}`", ""]
    if (cfg.get("generate") or {}).get("engine") == "vllm":
        lines += [f"> {VLLM_NOTE}", ""]
    sections = [("1. Data and drops", lambda: _data(run, cfg)), ("2. Labels and yield", lambda: _labels(run, cfg)),
                ("3. Sampled check", lambda: _sampled(run)), ("4. Probe sweep", lambda: _sweep(run)),
                ("5. Gate", lambda: _gate(run)), ("6. Diagnostics", lambda: _diagnostics(run)),
                ("7. Generalization", lambda: _generalization(run)),
                ("8. Steering", lambda: _steering(run, cfg, gate_passed))]
    for title, build in sections:
        lines += [f"## {title}", "", build(), ""]
    out = run / "report.md"
    out.write_text("\n".join(lines))
    return out
