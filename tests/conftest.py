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
                                                     **(overrides or {})})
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


@pytest.fixture
def synthetic_run_dir(tmp_path):
    """Minimal versions of every artifact the report reads (all stages done, gate passed)."""
    import json
    import numpy as np

    root = tmp_path / "synthetic"
    _, targets = _write_extract_artifacts(root)
    rng_ = np.random.default_rng(1)
    models = ["probe", "avg_probe", "b1", "b2", "shuffled", "length"]
    for ds in ("judgebench", "rewardbench"):
        d = root / "probes" / ds
        d.mkdir(parents=True)
        t = targets[targets.dataset == ds]
        t.assign(row=range(len(t))).to_parquet(d / "table.parquet")
        pd.DataFrame([{"item_id": i, "row": r, "layer": 2, "model": "probe", "pred": 0.0}
                      for r, i in enumerate(t.item_id)]).to_parquet(d / "oof.parquet")
        pd.DataFrame([{"layer": layer, "model": m, "spearman_row": float(rng_.uniform(0, 1)),
                       "spearman_item": float(rng_.uniform(0, 1)), "r2_row": float(rng_.uniform(0, 1)),
                       "r2_item": float(rng_.uniform(0, 1)), "sign_acc": 0.6}
                      for layer in (-1, 0, 1, 2, 3) for m in models]).to_parquet(d / "sweep.parquet")
        pd.DataFrame([{"tertile": k, "abs_c_lo": k * 1.0, "abs_c_hi": k + 1.0, "n_items": 8,
                       "spearman_row": 0.3, "spearman_item": 0.4} for k in range(3)]).to_parquet(d / "tertiles.parquet")
        (d / "flags.json").write_text(json.dumps({"precision": 0.6, "recall": 0.5, "auroc": 0.7}))
    boot = {"mean": 0.2, "lo": 0.05, "hi": 0.35, "n_valid": 2000}
    (root / "probes" / "gate.json").write_text(json.dumps({
        "dataset": "judgebench", "layer": 2, "passed": True, "b1": boot, "b2": boot,
        "report_only": {"rewardbench": {"passed": False, "b1": boot, "b2": {**boot, "lo": -0.1}}}}))
    gen = [{"train": a, "test": b, "model": m, "spearman": 0.3, "r2": 0.1}
           for a, b in (("judgebench", "rewardbench"), ("rewardbench", "judgebench")) for m in ("probe", "b1", "b2")]
    pd.DataFrame(gen).to_parquet(root / "probes" / "generalization.parquet")
    (root / "probes" / "generalization.json").write_text(json.dumps({"skipped": [
        {"train": "judgebench-gpt", "test": "judgebench-claude", "reason": "empty split"}]}))

    (root / "steering").mkdir()
    sel, res, table, verdicts = {}, [], [], {}
    for ds in ("judgebench", "rewardbench"):
        for direction, seed, mode in (("mean_diff", 0, "fixed"), ("random", 1, "fixed")):
            key = f"{ds}|{direction}|{seed}|{mode}"
            sel[key] = {"layer": 2, "alpha": 1.0, "infeasible": False}
            for alpha in (0.0, 0.5, 1.0):
                for item in range(4):
                    for run in (1, 2):
                        res.append({"dataset": ds, "fold": item, "item_id": f"{ds}-{item}", "run": run,
                                    "direction": direction, "seed": seed, "mode": mode, "layer": 2,
                                    "alpha": alpha, "logit_x": (1.0 - alpha * item / 4) if run == 1 else 0.0,
                                    "logit_y": 0.0, "label_mass": 0.9})
            for cond, alpha in (("unsteered", 0.0), ("steered", 1.0)):
                table.append({"dataset": ds, "direction": direction, "seed": seed, "mode": mode,
                              "condition": cond, "layer": 2, "alpha": alpha, "mean_p": 0.1, "mean_abs_p": 1.0 - alpha / 2,
                              "mean_abs_c": 0.7, "mean_abs_d": 1.2 - alpha / 2,
                              "pc": 0.5 + alpha / 4, "pf": 0.1, "pf_cond": 0.2, "accuracy": 0.7,
                              "ceiling_accuracy": 0.8, "label_mass": 0.9, "rs": 0.9, "n_items": 12})
            verdicts[key] = {"pc_up": True, "abs_p_down": True, "beats_random": None, "noninferior": None,
                             "acc_gain": None, "label_mass_ok": True, "success": True, "exploratory": False,
                             "delta_acc": {"mean": 0.0, "lo": -0.01, "hi": 0.01, "n_valid": 2000}}
    (root / "steering" / "selected.json").write_text(json.dumps(sel))
    pd.DataFrame(res).to_parquet(root / "steering" / "results.parquet")
    (root / "evaluate").mkdir()
    pd.DataFrame(table).to_parquet(root / "evaluate" / "steering_table.parquet")
    (root / "evaluate" / "verdicts.json").write_text(json.dumps(verdicts))
    (root / "evaluate" / "rs.json").write_text(json.dumps({"judgebench": {"rs": 0.8, "n": 24},
                                                           "rewardbench": {"rs": 0.9, "n": 24}}))
    for s in ("train", "steer", "evaluate"):
        (root / "stages" / f"{s}.done").write_text("h")
    return root
