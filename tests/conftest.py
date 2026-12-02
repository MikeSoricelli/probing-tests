from pathlib import Path

# Tests load configs by relative path, so run them from the repo root.
import os

os.chdir(Path(__file__).resolve().parent.parent)

import pandas as pd

from positional_probe.data import ITEM_COLUMNS


def _one_item(gold):
    row = ["i", "judgebench", "test", "gpt", "g", "Q", "rx", "ry", gold, "test"]
    return pd.DataFrame([row], columns=ITEM_COLUMNS)


ITEMS_X_GOLD = _one_item("X")
ITEMS_Y_GOLD = _one_item("Y")

import pytest

from positional_probe.prompts import Label

TINY = "hf-internal-testing/tiny-random-LlamaForCausalLM"


@pytest.fixture(scope="session")
def tok():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(TINY)


@pytest.fixture
def tok_or_none():
    return None


@pytest.fixture
def items_df():
    rows = [[f"i{k}", "judgebench", "test", "gpt", f"g{k}", f"Q{k}", f"rx{k}", f"ry{k}", "X" if k % 2 else "Y", "test"]
            for k in range(20)]
    return pd.DataFrame(rows, columns=ITEM_COLUMNS)


@pytest.fixture
def fake_pool():
    words = ["Owl", "Elm", "Fox", "Oak", "Bay", "Ivy", "Fern", "Moss", "Pine", "Wren"]
    return [Label(w, 100 + i, w) for i, w in enumerate(words)]


@pytest.fixture
def item_row(items_df, fake_pool):
    from positional_probe.prompts import assign_labels
    import numpy as np
    return assign_labels(items_df, fake_pool, np.random.default_rng(0)).iloc[0]


def render_fixture(tok, filler):
    """Rendered prompt for a fixed question and labels (Fox/Owl), with `filler` as response X."""
    from positional_probe.prompts import render
    row = pd.Series({"question": "Q", "response_x": filler, "response_y": "ry",
                     "label_x": "Fox", "label_y": "Owl"})
    return render(row, 1, tok, "v2", True)


@pytest.fixture
def two_split_table():
    """JudgeBench-like table: groups g0-g2 appear in both gpt and claude splits, g3-g5 only gpt, g6-g7 only claude."""
    rows = []
    for g, splits in {0: "gc", 1: "gc", 2: "gc", 3: "g", 4: "g", 5: "g", 6: "c", 7: "c"}.items():
        for s in splits:
            for run in (1, 2):
                rows.append({"item_id": f"i{g}{s}", "run": run, "group_key": f"g{g}",
                             "meta_split": "gpt" if s == "g" else "claude"})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- steering selection fixtures

# tiny_test.yaml relaxes the quality gate so a random model runs end to end; unit tests want the real one.
STRICT_QUALITY = {"quality.min_label_mass": 0.9, "quality.drop_budget": 0.05, "quality.eps": 0.5}


@pytest.fixture
def cfg():
    from positional_probe.config import load_config
    return load_config("configs/tiny_test.yaml")


# ---------------------------------------------------------------- report fixtures

POOL_SOURCES = ("rb-chat", "mt-bench")


def write_v2_run(root, *, n_pool=80, n_test=20, n_layers=3, d_model=8, low_mass=None, seed=0):
    """v2 run folder with items, logits, targets, activations (pre, readout) and metadata.

    Pool pairs alternate POOL_SOURCES, two pairs per group_key; test pairs are judgebench, one per group.
    Each pair has c = ±U(1, 3) (never a near-tie) and p ~ N(0, 3), so d1 = c + p/2, d2 = -c + p/2 and
    about a quarter of pairs are inconsistent. `low_mass=(dataset, n)` gives the first n pairs of that
    dataset label_mass 0.5 (dropped, counting toward the drop budget). Logits also hold "sampled" rows
    for the first three pool items, which must be ignored downstream. Activation rows are the unsteered
    rows in shuffled order; at (pos, layer) X = noise + (layer + 1) * y_run * e_k, with k = 0 at pre and
    k = 1 at readout, so every cell carries the per-run label.
    """
    import json
    import numpy as np
    from positional_probe.config import QualityCfg
    from positional_probe.targets import compute_targets

    g = np.random.default_rng(seed)
    item_rows = []
    for k in range(n_pool):
        ds = POOL_SOURCES[k % len(POOL_SOURCES)]
        item_rows.append({"item_id": f"pool-{k}", "dataset": ds, "role": "pool", "source": ds,
                          "group_key": f"pg{k // 2}"})
    for k in range(n_test):
        item_rows.append({"item_id": f"jb-{k}", "dataset": "judgebench", "role": "test", "source": "gpt",
                          "group_key": f"jg{k}"})
    items = pd.DataFrame(item_rows)
    n = len(items)
    items["question"] = "Q"
    items["response_x"] = ["x" * int(v) for v in g.integers(5, 60, n)]
    items["response_y"] = ["y" * int(v) for v in g.integers(5, 60, n)]
    items["gold"] = np.where(g.random(n) < 0.5, "X", "Y")
    items["meta_split"] = items.source
    items = items[ITEM_COLUMNS].assign(label_x="Fox", label_y="Owl", token_x=1, token_y=2)

    c = np.where(g.random(n) < 0.5, -1.0, 1.0) * g.uniform(1, 3, n)
    p = g.normal(0, 3, n)
    d1, d2 = c + p / 2, -c + p / 2
    mass = np.full(n, 0.95)
    if low_mass is not None:
        ds, m = low_mass
        mass[np.flatnonzero(items.dataset.to_numpy() == ds)[:m]] = 0.5
    rows = []
    for i, it in enumerate(items.itertuples()):
        for run, lx, ly in ((1, d1[i], 0.0), (2, 0.0, d2[i])):  # run 1: d = x - y; run 2: d = y - x
            rows.append({"item_id": it.item_id, "run": run, "setting": "unsteered", "logit_x": lx, "logit_y": ly,
                         "label_mass": mass[i], "n_prompt_tokens": 100 + len(it.response_x) + len(it.response_y),
                         "reasoning_tokens": int(g.integers(50, 400)), "hit_limit": bool(g.random() < 0.1),
                         "stop_reason": "eos", "written_verdict": "Fox", "written_agrees": True,
                         "drop_reason": None})
    for it in items.iloc[:3].itertuples():
        for run in (1, 2):
            rows.append({**rows[0], "item_id": it.item_id, "run": run, "setting": "sampled",
                         "logit_x": float(g.normal()), "logit_y": float(g.normal())})
    logits = pd.DataFrame(rows)
    logits["drop_reason"] = logits.drop_reason.astype(object)
    logits["reasoning_tokens"] = logits.reasoning_tokens.astype("Int64")
    for col in ("hit_limit", "written_agrees"):
        logits[col] = logits[col].astype("boolean")
    targets = compute_targets(logits, items, QualityCfg())

    uns = logits[logits.setting == "unsteered"]
    index = uns.iloc[g.permutation(len(uns))][["item_id", "run"]].reset_index(drop=True)
    index.insert(0, "row", np.arange(len(index)))
    t = targets.set_index("item_id")
    y_run = np.where(index.run == 1, t.y1.reindex(index.item_id), t.y2.reindex(index.item_id)).astype(float)
    root = Path(root)
    for k, pos in enumerate(("pre", "readout")):
        (root / "activations" / pos).mkdir(parents=True, exist_ok=True)
        for layer in range(n_layers):
            a = g.normal(size=(len(index), d_model)) + (layer + 1) * y_run[:, None] * np.eye(d_model)[k]
            np.save(root / "activations" / pos / f"layer_{layer:02d}.npy", a.astype(np.float16))
    index.to_parquet(root / "activations" / "index.parquet")
    items.to_parquet(root / "items.parquet")
    logits.to_parquet(root / "logits.parquet")
    targets.to_parquet(root / "targets.parquet")
    (root / "metadata.json").write_text(json.dumps({
        "model": "tiny", "quant": "none", "dtype": "float32", "gpu": None, "package_version": "0.0",
        "git_commit": "abc", "config_hash": "h", "n_layers": n_layers, "d_model": d_model}))
    return {"items": items, "logits": logits, "targets": targets, "index": index}


@pytest.fixture
def v2_run(tmp_path):
    """Factory: (cfg, run, data) for a synthetic v2 run folder under tmp_path (see write_v2_run)."""
    from positional_probe.config import load_config
    from positional_probe.runs import RunDir

    def make(overrides=None, **kw):
        cfg = load_config("configs/tiny_test.yaml", {"output_dir": str(tmp_path), "probe.n_splits": 3,
                                                     **STRICT_QUALITY, **(overrides or {})})
        run = RunDir(cfg)
        return cfg, run, write_v2_run(run.path, **kw)
    return make


def _write_extract_artifacts(root, n=24):
    """v2 extract-stage artifacts (see write_v2_run) plus config and the extract marker."""
    data = write_v2_run(root, n_pool=n, n_test=n)
    (root / "stages").mkdir(exist_ok=True)
    (root / "config.yaml").write_text("name: synthetic\n")
    (root / "stages" / "extract.done").write_text("h")
    return data["items"], data["targets"]


@pytest.fixture
def partial_run_dir(tmp_path):
    """Run folder with only extract-stage artifacts."""
    root = tmp_path / "partial"
    _write_extract_artifacts(root)
    return root


def _boot(mean, lo, hi):
    return {"mean": mean, "lo": lo, "hi": hi, "n_valid": 2000}


def write_report_run(root, *, gate_passed=True, low_mass=None, engine="hf", model="tiny-test", n=24):
    """Every artifact the report reads, in v2 form (items/logits/targets from write_v2_run), all stages done.

    The slot|0|fixed setting is feasible with a full verdict; detection|0|fixed is infeasible (the short
    verdict shape). Steered readouts on the selection set shrink the position term as alpha grows.
    """
    import json
    import numpy as np
    import yaml
    from positional_probe.config import config_to_dict, load_config

    root = Path(root)
    data = write_v2_run(root, n_pool=n, n_test=n, low_mass=low_mass)
    targets = data["targets"]
    cfg = load_config("configs/tiny_test.yaml", {"model.name": model, "generate.engine": engine, **STRICT_QUALITY})
    (root / "config.yaml").write_text(yaml.safe_dump(config_to_dict(cfg), sort_keys=False))
    (root / "stages").mkdir(exist_ok=True)
    probes = root / "probes"
    probes.mkdir()

    cells = [{"position": pos, "layer": layer, "auroc": 0.55 + 0.05 * layer + (0.1 if pos == "pre" else 0.0),
              "pr_auc": 0.5, "n_rows": 40, "n_positive": 12, "C": None, "fixed_C": False, "C_source": None,
              "post_final_norm": layer == 2} for pos in ("pre", "readout") for layer in range(3)]
    base = {"auroc": 0.6, "pr_auc": 0.5}
    (probes / "sweep.json").write_text(json.dumps({
        "primary": {"position": "pre", "layer": 1}, "primary_fold_C": [1.0], "median_C": 1.0, "final_C": 1.0,
        "positive_rate": 0.3, "n_layers": 3, "cells": cells, "b1": base, "b2": {"auroc": 0.62, "pr_auc": 0.5}}))
    ok = {"auroc": 0.7, "pr_auc": 0.6}
    (probes / "gate.json").write_text(json.dumps({
        "passed": gate_passed, "vs_b1": _boot(0.1, 0.02, 0.2), "vs_b2": _boot(0.08, 0.01, 0.15),
        "n_rows": 40, "n_positive": 12, "positive_rate": 0.3,
        "judgebench": {"probe": ok, "b1": base, "b2": base},
        "per_meta_split": {"gpt": {"n_rows": 20, "n_positive": 6, "probe": ok, "b1": base, "b2": base},
                           "claude": {"n_rows": 20, "n_positive": 6, "probe": ok, "b1": base, "b2": base}},
        "pool_oof": {"report_only": True, "passed": False, "vs_b1": _boot(0.0, -0.1, 0.1),
                     "vs_b2": _boot(0.0, -0.1, 0.1), "probe": ok, "b1": base, "b2": base}}))
    (probes / "generalization.json").write_text(json.dumps({
        ds: {"n_rows": 30, "n_positive": 9, "n_group_overlap_excluded": 2, "probe": ok, "b1": base, "b2": base}
        for ds in ("rb-chat", "mt-bench")}))
    (probes / "diagnostics.json").write_text(json.dumps({
        "tertiles": [{"tertile": k, "abs_c_lo": k + 1.0, "abs_c_hi": k + 2.0, "n": 10, "auroc": 0.6}
                     for k in range(3)],
        "matched": {"n_pairs": {"rb-chat": 4, "mt-bench": 3}, "auroc": 0.65},
        "shuffled": {"auroc": 0.5, "n_scored": 40},
        "length_only": {"pool": 0.55, "n_scored": 40, "judgebench": 0.52},
        "learning_curve": [{"frac": f, "n_pos_rows": int(f * 24), "pool_oof_auroc": 0.5 + f / 4,
                            "judgebench_auroc": 0.5 + f / 5, "n_scored": 40} for f in (0.25, 0.5, 1.0)],
        "pca": [{"k": 4, "pool_oof_auroc": 0.6, "judgebench_auroc": 0.58, "n_scored": 40, "note": None},
                {"k": 64, "pool_oof_auroc": None, "judgebench_auroc": None, "n_scored": 0,
                 "note": "skipped: k=64 >= min(inner_train_rows, d)=8"}],
        "eps_sensitivity": [{"dataset": ds, "eps": e, "n_pairs": 20, "n_positive_pairs": 6, "pc": 0.7}
                            for ds in ("rb-chat", "judgebench") for e in (0, 0.25, 0.5, 1)]}))

    # steering: selection-set readouts at the baseline and the feasible settings
    kept = targets[~targets.dropped & (targets.role == "pool")].head(12)
    sel_settings = [("slot", 0, "fixed", 1), ("slot", 0, "fixed", 2), ("random", 0, "fixed", 2)]
    rows = []
    for t in kept.itertuples():
        for run in (1, 2):
            def row(sid, direction, seed, mode, layer, alpha, shrink):
                d = (t.c if run == 1 else -t.c) + (1 - shrink) * t.p / 2
                return {"item_id": t.item_id, "run": run, "set": "selection", "setting_id": sid,
                        "direction": direction, "seed": seed, "mode": mode, "layer": layer, "alpha": alpha,
                        "logit_x": d if run == 1 else 0.0, "logit_y": 0.0 if run == 1 else d,
                        "label_mass": 0.95, "reasoning_tokens": 100, "hit_limit": False, "written_agrees": True,
                        "fallback": False}
            rows.append(row("hf-unsteered", "none", -1, "none", -1, 0.0, 0.0))
            for d, seed, mode, layer in sel_settings:
                for alpha in (1.0, 2.0):
                    rows.append(row(f"{d}-{seed}-{mode}-L{layer:02d}-a{alpha:g}", d, seed, mode, layer, alpha,
                                    0.0 if d == "random" else min(alpha / 2, 1.0)))
    steer = root / "steering"
    steer.mkdir()
    pd.DataFrame(rows).to_parquet(steer / "results.parquet")
    (steer / "selected.json").write_text(json.dumps({
        "settings": {"slot|0|fixed": {"layer": 1, "alpha": 2.0, "pc": 0.9, "setting_id": "slot-0-fixed-L01-a2"},
                     "detection|0|fixed": None,
                     "random|0|fixed": {"layer": 2, "alpha": 2.0, "pc": 0.5, "setting_id": "random-0-fixed-L02-a2"}},
        "best_random": 0, "gate_passed": gate_passed, "sets": {"selection": 12, "report_pool": 12, "report_test": 12},
        "sidedness": "primacy", "layers": [1, 2], "fallback": {"0": False, "pool": True},
        "cosines": {"pool": {"1": {"all_runs|detection": 0.4, "all_runs|slot": 0.9, "detection|slot": 0.3},
                             "2": {"all_runs|detection": 0.5, "all_runs|slot": 0.8, "detection|slot": 0.2}}}}))

    def metrics(pc, acc=0.7):
        return {"pc": pc, "positive_rate": 0.3 * (1 - pc / 2), "pf": 0.1, "pf_cond": 0.2, "accuracy": acc,
                "ceiling_accuracy": 0.8, "label_mass": 0.95, "mean_reasoning_tokens": 100.0,
                "hit_limit_rate": 0.1, "written_agreement": 0.9, "n_pairs": 12}
    table = [{"set": s, "setting_id": sid, "direction": d, "seed": seed, "mode": mode, "layer": layer,
              "alpha": alpha, **metrics(pc)}
             for s in ("report_pool", "report_test")
             for sid, d, seed, mode, layer, alpha, pc in (
                 ("hf-unsteered", "none", -1, "none", -1, 0.0, 0.5),
                 ("slot-0-fixed-L01-a2", "slot", 0, "fixed", 1, 2.0, 0.8),
                 ("random-0-fixed-L02-a2", "random", 0, "fixed", 2, 2.0, 0.5))]
    ev = root / "evaluate"
    ev.mkdir()
    pd.DataFrame(table).to_parquet(ev / "table.parquet")
    (ev / "verdicts.json").write_text(json.dumps({
        "gate_passed": gate_passed, "exploratory": not gate_passed, "best_random": 0,
        "verdicts": {
            "slot|0|fixed": {"setting_id": "slot-0-fixed-L01-a2", "layer": 1, "alpha": 2.0, "pc_up": True,
                             "positive_down": True, "beats_random_pc": True, "beats_random_pos": True,
                             "noninferior": True, "label_mass_ok": True, "reasoning_ok": True, "success": True,
                             "delta_vs_unsteered": {"pc": _boot(0.3, 0.2, 0.4), "positive": _boot(-0.1, -0.2, -0.05),
                                                    "accuracy": _boot(0.0, -0.01, 0.01)},
                             "delta_vs_random": {"pc": _boot(0.3, 0.2, 0.4), "positive": _boot(-0.1, -0.2, -0.05)},
                             "report_test": {"steered": metrics(0.8), "unsteered": metrics(0.5),
                                             "delta_vs_unsteered": {"pc": _boot(0.3, 0.1, 0.5),
                                                                    "positive": _boot(-0.1, -0.2, 0.0),
                                                                    "accuracy": _boot(0.0, -0.02, 0.02)}},
                             "exploratory": not gate_passed},
            "detection|0|fixed": {"success": False, "reason": "infeasible", "exploratory": not gate_passed}},
        "sampled_check": {"rs": 0.85, "n_rows": 40, "k": 3, "off_format_rate": 0.02, "majority_flip_share": 0.4,
                          "n_greedy_positive": 9},
        "vllm_hf_agreement": 0.97 if engine == "vllm" else None}))
    for s in ("extract", "train", "steer", "evaluate"):
        (root / "stages" / f"{s}.done").write_text("h")
    return data


@pytest.fixture
def synthetic_run_dir(tmp_path):
    """Every artifact the report reads (all stages done, gate passed, no budget breach)."""
    write_report_run(tmp_path / "synthetic")
    return tmp_path / "synthetic"


@pytest.fixture
def report_run(tmp_path):
    """Factory: run folder with the report artifacts; kwargs go to write_report_run."""
    count = iter(range(1000))

    def make(**kw):
        root = tmp_path / f"custom{next(count)}"
        write_report_run(root, **kw)
        return root
    return make
