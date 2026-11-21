"""Markdown report and figures from a run folder (spec 10.3). CPU only: no torch or transformers import."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

from .config import ProbeCfg, SteerCfg  # noqa: E402
from .targets import add_run_d  # noqa: E402

DATASETS = ("judgebench", "rewardbench")
SWEEP_MODELS = ("probe", "avg_probe", "b1", "b2")
NOT_RUN = "_not run_"
LABEL_MASS_WARN = 0.9


# ---------------------------------------------------------------- helpers

def _fmt(v) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "-"
    if isinstance(v, (bool, np.bool_)):
        return "yes" if v else "no"
    if isinstance(v, (float, np.floating)):
        return f"{v:.3f}"
    return str(v)


def md_table(df: pd.DataFrame) -> str:
    """Tiny markdown table (avoids a tabulate dependency)."""
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    lines += ["| " + " | ".join(_fmt(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


def _read_parquet(path: Path) -> pd.DataFrame | None:
    return pd.read_parquet(path) if path.exists() else None


def _read_json(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def _save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def _present(run: Path, name: str, datasets=DATASETS) -> list[str]:
    return [ds for ds in datasets if (run / "probes" / ds / name).exists()]


def _grid(n: int, w: float = 4.5, h: float = 3.5):
    fig, axes = plt.subplots(1, n, figsize=(w * n, h), squeeze=False)
    return fig, axes[0]


# ---------------------------------------------------------------- figures (one function each)

def fig_layer_sweep(run: Path, out: Path) -> bool:
    sweeps = {ds: pd.read_parquet(run / "probes" / ds / "sweep.parquet") for ds in _present(run, "sweep.parquet")}
    if not sweeps:
        return False
    fig, axes = _grid(len(sweeps))
    for ax, (ds, sw) in zip(axes, sweeps.items()):
        for i, model in enumerate(SWEEP_MODELS):
            m = sw[sw.model == model]
            if m.empty:
                continue
            color = f"C{i}"
            if (m.layer < 0).all():  # output-only baselines have no layer: draw as a reference line
                ax.axhline(m.spearman_row.iloc[0], color=color, ls="--", label=model)
            else:
                m = m.sort_values("layer")
                ax.plot(m.layer, m.spearman_row, marker="o", color=color, label=model)
        ax.set_title(ds)
        ax.set_xlabel("layer")
        ax.set_ylabel("Spearman (row level)")
        ax.legend(fontsize=8)
    _save(fig, out)
    return True


def _kept(targets: pd.DataFrame) -> pd.DataFrame:
    return targets[~targets.dropped]


def _hist(targets: pd.DataFrame, col: str, out: Path, xlabel: str) -> None:
    kept = _kept(targets)
    dss = [ds for ds in DATASETS if (kept.dataset == ds).any()]
    fig, axes = _grid(max(len(dss), 1))
    for ax, ds in zip(axes, dss):
        ax.hist(kept.loc[kept.dataset == ds, col], bins=30)
        ax.set_title(f"{ds} (n={int((kept.dataset == ds).sum())})")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("items")
    _save(fig, out)


def fig_p_hist(targets, out):
    _hist(targets, "p", out, "p = d1 + d2 (p > 0 = primacy)")


def fig_abs_c_hist(targets, out):
    _hist(targets, "abs_c", out, "|c| (content preference strength)")


def fig_p_vs_abs_c(targets: pd.DataFrame, out: Path) -> None:
    kept = _kept(targets)
    dss = [ds for ds in DATASETS if (kept.dataset == ds).any()]
    fig, axes = _grid(max(len(dss), 1))
    for ax, ds in zip(axes, dss):
        sub = kept[kept.dataset == ds]
        ax.scatter(sub.abs_c, sub.p, s=10, alpha=0.6)
        ax.axhline(0, color="grey", lw=0.5)
        ax.set_title(ds)
        ax.set_xlabel("|c|")
        ax.set_ylabel("p")
    _save(fig, out)


def _alpha_curve_table(run: Path) -> pd.DataFrame | None:
    """Mean |p| per (dataset, direction, seed, mode, alpha) at the selected layer; alpha 0 is the reference."""
    results = _read_parquet(run / "steering" / "results.parquet")
    selected = _read_json(run / "steering" / "selected.json")
    if results is None or not selected:
        return None
    d = add_run_d(results)
    ref = d[d.direction == "none"]
    out = []
    for key, v in selected.items():
        ds, direction, seed, mode = key.split("|")
        rows = d[(d.dataset == ds) & (d.direction == direction) & (d.seed == int(seed)) & (d["mode"] == mode)
                 & (d.layer == v["layer"])]
        rows = pd.concat([rows, ref[ref.dataset == ds].assign(direction=direction, seed=int(seed), mode=mode)])
        p = rows.groupby(["alpha", "item_id"]).d.agg(["sum", "count"])
        p = p[p["count"] == 2]["sum"].abs().groupby("alpha").mean()
        out += [{"dataset": ds, "direction": direction, "seed": int(seed), "mode": mode, "alpha": a,
                 "mean_abs_p": m, "selected": a == v["alpha"]} for a, m in p.items()]
    return pd.DataFrame(out) if out else None


def fig_alpha_curves(run: Path, out: Path) -> bool:
    curves = _alpha_curve_table(run)
    if curves is None:
        return False
    dss = [ds for ds in DATASETS if (curves.dataset == ds).any()]
    fig, axes = _grid(len(dss), w=5.5)
    for ax, ds in zip(axes, dss):
        for (direction, seed, mode), g in curves[curves.dataset == ds].groupby(["direction", "seed", "mode"]):
            g = g.sort_values("alpha")
            ax.plot(g.alpha, g.mean_abs_p, marker="o", label=f"{direction}/{mode}/s{seed}")
        ax.set_title(f"{ds} (alpha 0 = unsteered; all folds)")
        ax.set_xlabel("alpha (units of s)")
        ax.set_ylabel("mean |p|")
        ax.legend(fontsize=7)
    _save(fig, out)
    return True


# ---------------------------------------------------------------- sections

def _section_data(run: Path, targets, logits, items) -> str:
    if targets is None or items is None:
        return NOT_RUN
    meta = _read_json(run / "metadata.json") or {}
    lines = []
    if meta:
        lines.append(f"Model `{meta.get('model')}`, quant `{meta.get('quant')}`, dtype `{meta.get('dtype')}`, "
                     f"layers {meta.get('n_layers')}, d_model {meta.get('d_model')}, "
                     f"package {meta.get('package_version')} @ `{meta.get('git_commit')}`, "
                     f"config hash `{meta.get('config_hash')}`.\n")
    rs = _read_json(run / "evaluate" / "rs.json") or {}
    rows, warns = [], []
    for ds in DATASETS:
        t = targets[targets.dataset == ds]
        if t.empty:
            continue
        ids = set(t.item_id)
        mass = float(logits[logits.item_id.isin(ids)].label_mass.mean()) if logits is not None else float("nan")
        if mass < LABEL_MASS_WARN:
            warns.append(f"WARNING: mean label_mass for {ds} is {mass:.3f} (< {LABEL_MASS_WARN}); "
                         "the label readout may be unreliable.")
        reasons = t.drop_reason.dropna().value_counts().to_dict()
        rows.append({"dataset": ds, "items": len(t), "kept": int((~t.dropped).sum()), "dropped": int(t.dropped.sum()),
                     "drops by reason": ", ".join(f"{k}: {v}" for k, v in reasons.items()) or "none",
                     "mean label_mass": mass, "RS (T=1)": rs.get(ds, {}).get("rs", float("nan"))})
    lines.append(md_table(pd.DataFrame(rows)))
    lines += [""] + warns
    if not rs:
        lines.append("\nRS baseline: not run (evaluate stage missing).")
    return "\n".join(lines)


def _section_targets(run: Path, targets, made: dict) -> str:
    if targets is None:
        return NOT_RUN
    kept = _kept(targets)
    lines = ["Figures: " + ", ".join(f"![{n}](figures/{n}.png)" for n in ("p_hist", "abs_c_hist", "p_vs_abs_c")), ""]
    summ = kept.groupby("dataset").agg(n=("p", "size"), mean_p=("p", "mean"), mean_abs_p=("p", lambda s: s.abs().mean()),
                                       mean_abs_c=("abs_c", "mean"), consistent=("consistent", "mean"),
                                       ceiling_accuracy=("debiased_correct", "mean")).reset_index()
    lines.append(md_table(summ))
    table = _read_parquet(run / "evaluate" / "steering_table.parquet")
    if table is not None:
        un = table[table.condition == "unsteered"].drop_duplicates("dataset")
        lines += ["", "Unsteered metrics on the reporting folds (evaluate stage):", "",
                  md_table(un[["dataset", "n_items", "pc", "pf", "pf_cond", "accuracy", "ceiling_accuracy"]])]
    else:
        lines.append("\nUnsteered PC/PF/accuracy on reporting folds: not run (evaluate stage missing).")
    lines += ["", "PF > 0 = recency (opposite of p). `pf` uses Shi et al.'s global [-1, 1] bounds; `pf_cond` is "
              "normalized by the share of inconsistent pairs. Shi et al.'s per-judge bounds text is ambiguous, so "
              "both are reported. `ceiling_accuracy` is the both-orders (debiased) accuracy: c_gold > 0."]
    return "\n".join(lines)


def _section_sweep(run: Path, made: dict) -> str:
    dss = _present(run, "sweep.parquet")
    if not dss:
        return NOT_RUN
    gate = _read_json(run / "probes" / "gate.json") or {}
    meta = _read_json(run / "metadata.json") or {}
    lines = ["![layer_sweep](figures/layer_sweep.png)", ""]
    for ds in dss:
        sw = pd.read_parquet(run / "probes" / ds / "sweep.parquet")
        sw = sw[sw.model.isin(SWEEP_MODELS)]
        best = sw[sw.model == "probe"].sort_values("spearman_row", ascending=False).head(1)
        lines += [f"**{ds}**: best probe layer by row Spearman: "
                  f"{int(best.layer.iloc[0]) if len(best) else '-'} (primary layer: {gate.get('layer', '-')}).", ""]
        piv = sw.pivot_table(index="layer", columns="model", values=["spearman_row", "r2_row"])
        piv.columns = [f"{m} {k.replace('_row', '')}" for k, m in piv.columns]
        lines += [md_table(piv.reset_index()), ""]
    n = meta.get("n_layers")
    lines.append("Note: in HF models the last layer's hidden state is post-final-norm, unlike earlier layers, so "
                 "its scale is not comparable" + (f" (last layer = {n - 1})." if n else "."))
    return "\n".join(lines)


def _boot_cell(b: dict) -> str:
    return f"{_fmt(b.get('mean'))} [{_fmt(b.get('lo'))}, {_fmt(b.get('hi'))}] (n_valid {b.get('n_valid')})"


def _gate_passed(gate: dict | None) -> bool:
    return bool(gate and gate.get("passed") and not gate.get("skipped"))


def _section_gate(gate) -> str:
    if gate is None:
        return NOT_RUN
    verdict = "PASSED" if _gate_passed(gate) else "FAILED" if not gate.get("skipped") else "SKIPPED"
    lines = [f"Gate on {gate.get('dataset')} at layer {gate.get('layer')}: **{verdict}**"
             + (f" ({gate['skipped']})" if gate.get("skipped") else "") + ".",
             "", "Paired group-bootstrap difference in Spearman, probe minus baseline (mean [95% CI]); "
             "the gate passes when both lower bounds exceed 0.", ""]
    rows = []
    if "b1" in gate:
        rows += [{"dataset": gate["dataset"], "vs": b, "diff (probe - B)": _boot_cell(gate[b])} for b in ("b1", "b2")]
    for ds, r in (gate.get("report_only") or {}).items():
        rows += [{"dataset": f"{ds} (report only)", "vs": b, "diff (probe - B)": _boot_cell(r[b])} for b in ("b1", "b2")]
    if rows:
        lines.append(md_table(pd.DataFrame(rows)))
    return "\n".join(lines)


def _section_diag(run: Path) -> str:
    dss = _present(run, "sweep.parquet")
    if not dss:
        return NOT_RUN
    gate = _read_json(run / "probes" / "gate.json") or {}
    primary = gate.get("layer")
    lines = []
    for ds in dss:
        sw = pd.read_parquet(run / "probes" / ds / "sweep.parquet")
        sub = sw[sw.model.isin(("probe", "length", "shuffled")) & ((sw.layer == primary) | (sw.layer < 0))]
        lines += [f"**{ds}**: length features and shuffled-target control (layer {primary} where layered):", "",
                  md_table(sub[["model", "layer", "spearman_row", "r2_row", "sign_acc"]]), ""]
        tert = _read_parquet(run / "probes" / ds / "tertiles.parquet")
        lines += ["Probe Spearman within |c| tertiles:", "",
                  md_table(tert) if tert is not None else NOT_RUN, ""]
    return "\n".join(lines)


def _section_flags(run: Path) -> str:
    rows = []
    for ds in DATASETS:
        f = _read_json(run / "probes" / ds / "flags.json")
        if f:
            rows.append({"dataset": ds, **f})
    if not rows:
        return NOT_RUN
    return ("Flagging inconsistent pairs (precision/recall of the rule flag, AUROC of |p_hat|), primary layer:\n\n"
            + md_table(pd.DataFrame(rows)))


def _section_generalization(run: Path) -> str:
    gen = _read_parquet(run / "probes" / "generalization.parquet")
    if gen is None:
        return NOT_RUN
    skipped = (_read_json(run / "probes" / "generalization.json") or {}).get("skipped", [])
    lines = []
    for metric in ("spearman", "r2"):
        if gen.empty:
            break
        piv = gen.pivot_table(index=["train", "test"], columns="model", values=metric).reset_index()
        lines += [f"{metric} (train on `train`, test on `test`):", "", md_table(piv), ""]
    if skipped:
        lines += ["Skipped cells:", ""] + [f"- {s['train']} -> {s['test']}: {s['reason']}" for s in skipped]
    return "\n".join(lines)


def _fold_ranges(folds: list[int]) -> str:
    """[2, 3, 4] -> "2-4"; non-contiguous folds are listed: [0, 2, 4] -> "0, 2, 4"."""
    if len(folds) > 1 and folds == list(range(folds[0], folds[-1] + 1)):
        return f"{folds[0]}-{folds[-1]}"
    return ", ".join(map(str, folds))


def _reporting_folds(run: Path) -> str:
    """Folds not used for selection, from the run's config.yaml (dataclass defaults for missing keys)."""
    path = run / "config.yaml"
    raw = (yaml.safe_load(path.read_text()) or {}) if path.exists() else {}
    n_splits = (raw.get("probe") or {}).get("n_splits", ProbeCfg().n_splits)
    selection = (raw.get("steer") or {}).get("selection_folds", SteerCfg().selection_folds)
    return _fold_ranges([k for k in range(n_splits) if k not in selection])


def _section_steering(run: Path, gate) -> str:
    table = _read_parquet(run / "evaluate" / "steering_table.parquet")
    if table is None:
        return NOT_RUN
    verdicts = _read_json(run / "evaluate" / "verdicts.json") or {}
    selected = _read_json(run / "steering" / "selected.json") or {}
    lines = []
    if not _gate_passed(gate):
        lines += ["> **EXPLORATORY**: the probe gate failed or was skipped, so these steering results are "
                  "exploratory and the directions are not probe-validated.", ""]
    lines += ["![alpha_curves](figures/alpha_curves.png)", ""]
    keys = ["dataset", "direction", "seed", "mode"]
    un = table[table.condition == "unsteered"].set_index(keys)
    st = table[table.condition == "steered"].set_index(keys)
    rows = []
    for key, s in st.iterrows():
        u = un.loc[key]
        vkey = "|".join(map(str, key))
        v = verdicts.get(vkey, {})
        sel = selected.get(vkey, {})
        da = v.get("delta_acc") or {}
        rows.append({
            "dataset": key[0], "direction": key[1], "seed": key[2], "mode": key[3], "layer": s.layer, "alpha": s.alpha,
            "|p| before": u.mean_abs_p, "|p| after": s.mean_abs_p,
            "|c| before": u.get("mean_abs_c"), "|c| after": s.get("mean_abs_c"),
            "|d| before": u.get("mean_abs_d"), "|d| after": s.get("mean_abs_d"),
            "PC before": u.pc, "PC after": s.pc,
            "PF before": u.pf, "PF after": s.pf, "PF|cond before": u.pf_cond, "PF|cond after": s.pf_cond,
            "acc before": u.accuracy, "acc after": s.accuracy, "ceiling acc (both orders)": u.ceiling_accuracy,
            "label_mass before": u.label_mass, "label_mass after": s.label_mass,
            "RS before": u.rs, "RS after": s.rs, "n": s.n_items,
            "dAcc [CI]": f"{_fmt(da.get('mean'))} [{_fmt(da.get('lo'))}, {_fmt(da.get('hi'))}]" if da else "-",
            "pc_up": v.get("pc_up"), "abs_p_down": v.get("abs_p_down"), "beats_random": v.get("beats_random"),
            "noninferior": v.get("noninferior"), "label_mass_ok": v.get("label_mass_ok"),
            "SUCCESS": v.get("success"), "infeasible": sel.get("infeasible"),
        })
    lines += [md_table(pd.DataFrame(rows)), "",
              "Verdicts: `-` = check not applicable (random controls have no verdict; accuracy checks apply to "
              f"RewardBench only). Steering metrics are on the reporting folds ({_reporting_folds(run)}) only. "
              "PF > 0 = recency (opposite of p).",
              "",
              "`|c|` = mean |c| and `|d|` = mean (|d1| + |d2|) / 2. A drop in mean |p| accompanied by a "
              "proportional drop in mean |d| indicates margin compression, not debiasing."]
    return "\n".join(lines)


# ---------------------------------------------------------------- entry point

def build_report(run_path: Path) -> Path:
    run = Path(run_path)
    fig_dir = run / "figures"
    targets = _read_parquet(run / "targets.parquet")
    logits = _read_parquet(run / "logits.parquet")
    items = _read_parquet(run / "items.parquet")
    gate = _read_json(run / "probes" / "gate.json")

    made = {}
    if targets is not None:
        fig_p_hist(targets, fig_dir / "p_hist.png")
        fig_abs_c_hist(targets, fig_dir / "abs_c_hist.png")
        fig_p_vs_abs_c(targets, fig_dir / "p_vs_abs_c.png")
    made["layer_sweep"] = fig_layer_sweep(run, fig_dir / "layer_sweep.png")
    made["alpha_curves"] = fig_alpha_curves(run, fig_dir / "alpha_curves.png")

    sections = [
        ("1. Data", _section_data(run, targets, logits, items)),
        ("2. Targets", _section_targets(run, targets, made)),
        ("3. Layer sweep", _section_sweep(run, made)),
        ("4. Gate", _section_gate(gate)),
        ("5. Diagnostics", _section_diag(run)),
        ("6. Flags", _section_flags(run)),
        ("7. Generalization", _section_generalization(run)),
        ("8. Steering", _section_steering(run, gate)),
    ]
    meta = _read_json(run / "metadata.json") or {}
    parts = [f"# Position-bias probe report: {meta.get('model', run.name)}\n"]
    parts += [f"## {title}\n\n{body}\n" for title, body in sections]
    out = run / "report.md"
    out.write_text("\n".join(parts))
    return out
