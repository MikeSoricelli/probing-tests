import json

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge

from positional_probe.config import load_config
from positional_probe.metrics import spearman
from positional_probe.probe import (average_runs, dataset_table, fit_ridge, gate, gpt_to_claude_split,
                                    make_folds, oof_predict, run_gate_and_generalization, run_train)
from positional_probe.runs import RunDir
from positional_probe.targets import compute_targets


@pytest.fixture
def synthetic():
    """Rows = 2 runs per item, one group per item; X = noise + snr * p[:, None] * u."""
    def make(n_items=60, d=40, snr=1.0, twins_identical=False, seed=0):
        g = np.random.default_rng(seed)
        u = np.zeros(d); u[0] = 1.0
        p = g.normal(size=n_items)
        y = np.repeat(p, 2)
        groups = np.repeat(np.arange(n_items), 2)
        if twins_identical:
            # pure-noise X duplicated across twins, y independent of X
            X = np.repeat(g.normal(size=(n_items, d)), 2, axis=0)
        else:
            X = g.normal(size=(2 * n_items, d)) + snr * y[:, None] * u
        return X, y, groups
    return make


def test_folds_keep_groups_and_twins_together():
    groups = np.repeat(np.arange(20), 2)
    f = make_folds(groups, 5, np.random.default_rng(0), dataset="jb")
    for g in range(20):
        assert len(set(f[groups == g])) == 1
    assert set(f) == set(range(5))


def test_too_few_groups_clear_error():                         # Review Focus 4
    with pytest.raises(ValueError, match=r"jb: only 3 groups"):
        make_folds(np.array([0, 0, 1, 1, 2, 2]), 5, np.random.default_rng(0), dataset="jb")


def test_inner_cv_is_grouped(synthetic):
    # twins are identical rows and y is noise: an inner CV that splits twins rewards memorizing
    # (small alpha), a grouped one does not, so grouping must pick a strictly larger alpha
    alphas = list(np.logspace(-2, 6, 9))
    for seed in range(5):
        X, y, groups = synthetic(twins_identical=True, seed=seed)
        grouped = fit_ridge(X, y, groups, alphas).named_steps["ridge"].alpha
        twins_split = fit_ridge(X, y, np.arange(len(y)), alphas).named_steps["ridge"].alpha
        assert grouped > 1e-2
        assert grouped > twins_split


def test_probe_recovers_signal_and_beats_shuffled(synthetic):
    X, y, groups = synthetic(snr=3.0)
    folds = make_folds(groups, 5, np.random.default_rng(0), dataset="s")
    pred, _ = oof_predict(lambda a, b, g: fit_ridge(a, b, g, [1, 10, 100]), X, y, groups, folds)
    assert spearman(pred, y) > 0.6
    perm = np.repeat(np.random.default_rng(1).permutation(y[::2]), 2)
    pred_s, _ = oof_predict(lambda a, b, g: fit_ridge(a, b, g, [1, 10, 100]), X, perm, groups, folds)
    assert spearman(pred_s, y) < spearman(pred, y) - 0.4


def test_average_runs():
    X = np.array([[0., 2.], [2., 0.], [5., 5.], [7., 7.]]); ids = np.array(["a", "a", "b", "b"])
    Xa, u = average_runs(X, ids)
    np.testing.assert_allclose(Xa, [[1., 1.], [6., 6.]])
    assert list(u) == ["a", "b"]


@pytest.mark.parametrize("n,d,snr", [(30, 80, 1.0), (40, 25, 0.5), (24, 200, 0.2)])
def test_fast_ridge_matches_gridsearch(synthetic, n, d, snr):
    X, y, groups = synthetic(n_items=n, d=d, snr=snr, seed=n + d)
    groups = groups // 3  # several items per group, uneven sizes
    alphas = list(np.logspace(-2, 6, 9))
    ref = GridSearchCV(make_pipeline(StandardScaler(), Ridge()), {"ridge__alpha": alphas},
                       cv=GroupKFold(min(5, len(np.unique(groups)))),
                       scoring="neg_mean_squared_error").fit(X, y, groups=groups)
    fast = fit_ridge(X, y, groups, alphas)
    assert fast.named_steps["ridge"].alpha == ref.best_params_["ridge__alpha"]
    Xt = np.random.default_rng(9).normal(size=(17, d))
    np.testing.assert_allclose(fast.predict(Xt), ref.best_estimator_.predict(Xt), rtol=1e-6, atol=1e-8)


# ---------------------------------------------------------------- run-folder integration

N_LAYERS, D_MODEL = 3, 12


def _split(ds, k):
    """Judgebench splits: k < 10 alternate gpt/claude within shared groups, 10-21 gpt, 22+ claude."""
    if ds != "judgebench":
        return "test"
    return ("claude" if k % 2 else "gpt") if k < 10 else ("gpt" if k < 22 else "claude")


def _fake_run(tmp_path, n_jb=30, n_rb=20, primary_layer=None, datasets=None, jb_splits=False, layers=None):
    overrides = {"output_dir": str(tmp_path), "probe.n_splits": 3, "probe.ridge_alphas": [1.0, 100.0]}
    if layers is not None:
        overrides["probe.layers"] = layers
    if primary_layer is not None:
        overrides["probe.primary_layer"] = primary_layer
    if datasets is not None:
        overrides["data.datasets"] = datasets
    cfg = load_config("configs/tiny_test.yaml", overrides)
    run = RunDir(cfg)
    g = np.random.default_rng(0)
    rows = []
    for ds, n in (("judgebench", n_jb), ("rewardbench", n_rb)):
        for k in range(n):
            rows.append({"item_id": f"{ds}-{k}", "dataset": ds, "source": "s", "group_key": f"{ds}-g{k // 2}",
                         "question": "q", "response_x": "x" * int(g.integers(5, 50)),
                         "response_y": "y" * int(g.integers(5, 50)), "gold": "X" if k % 2 else "Y",
                         "meta_split": _split(ds, k) if jb_splits else "test", "label_x": "Fox", "label_y": "Owl", "token_x": 1, "token_y": 2})
    items = pd.DataFrame(rows)
    lrows = []
    for it in items.itertuples():
        bias, gap = g.normal(), g.normal()
        mass = 0.1 if it.item_id == "judgebench-0" else 0.95  # one dropped item
        # run 1: d1 = lx - ly = gap + bias/2 ; run 2: d2 = ly - lx = -gap + bias/2
        lrows.append({"item_id": it.item_id, "run": 1, "logit_x": gap + bias / 2, "logit_y": 0.0,
                      "label_mass": mass, "n_tokens": 100 + len(it.response_x), "drop_reason": None})
        lrows.append({"item_id": it.item_id, "run": 2, "logit_x": 0.0, "logit_y": -gap + bias / 2,
                      "label_mass": mass, "n_tokens": 101 + len(it.response_y), "drop_reason": None})
    logits = pd.DataFrame(lrows)
    logits["drop_reason"] = logits["drop_reason"].astype(object)
    targets = compute_targets(logits, items, 0.5)
    items.to_parquet(run.file("items.parquet"))
    logits.to_parquet(run.file("logits.parquet"))
    targets.to_parquet(run.file("targets.parquet"))
    # activation rows in a shuffled order, with p written along a direction
    order = g.permutation(len(logits))
    idx = logits.iloc[order][["item_id", "run"]].reset_index(drop=True)
    idx.insert(0, "row", np.arange(len(idx)))
    idx.to_parquet(run.file("activations/index.parquet"))
    p = targets.set_index("item_id")["p"].reindex(idx.item_id).to_numpy()
    for l in range(N_LAYERS):
        a = g.normal(size=(len(idx), D_MODEL)) + (l + 1) * p[:, None] * np.eye(D_MODEL)[0]
        np.save(run.file(f"activations/last/layer_{l:02d}.npy"), a.astype(np.float16))
    # mirrors RunDir.write_metadata, which does not record n_layers: the layer count comes from the files
    run.file("metadata.json").write_text(json.dumps({"model": "m", "quant": "none", "dtype": "float32"}))
    return cfg, run, targets, idx


def test_dataset_table_rows_folds_and_lengths(tmp_path):
    cfg, run, targets, idx = _fake_run(tmp_path)
    t = dataset_table(run, "judgebench")
    assert {"row", "item_id", "run", "group_key", "p", "d", "label_mass", "consistent", "abs_c",
            "len_first", "len_second", "fold", "meta_split", "n_tokens"} <= set(t.columns)
    assert "judgebench-0" not in set(t.item_id) and len(t) == 2 * 29
    assert set(t.fold) == {0, 1, 2}
    assert t.groupby("group_key").fold.nunique().max() == 1
    # rows point at the right activation index entries
    m = t.merge(idx, on="row", suffixes=("", "_idx"))
    assert (m.item_id == m.item_id_idx).all() and (m.run == m.run_idx).all()
    items = pd.read_parquet(run.file("items.parquet")).set_index("item_id")
    r = t.iloc[0]
    first, second = ("response_x", "response_y") if r.run == 1 else ("response_y", "response_x")
    assert r.len_first == len(items.loc[r.item_id, first]) and r.len_second == len(items.loc[r.item_id, second])
    # d is first-minus-second, so d1 + d2 == p
    assert np.allclose(t.groupby("item_id").d.sum(), t.groupby("item_id").p.first())
    pd.testing.assert_frame_equal(t, dataset_table(run, "judgebench"))  # deterministic
    pd.testing.assert_frame_equal(t, pd.read_parquet(run.file("probes/judgebench/table.parquet")))


def test_run_train_writes_artifacts(tmp_path):
    cfg, run, _, _ = _fake_run(tmp_path)
    run_train(cfg, run)
    assert run.stage_done("train")
    for ds in ("judgebench", "rewardbench"):
        base = run.path / "probes" / ds
        for l in range(N_LAYERS):
            for k in range(3):
                assert (base / f"layer_{l:02d}_fold{k}.joblib").exists()
        oof = pd.read_parquet(base / "oof.parquet")
        assert {"row", "item_id", "layer", "model", "pred"} <= set(oof.columns)
        n_rows = len(pd.read_parquet(base / "table.parquet"))
        counts = oof.groupby(["model", "layer"]).size()
        assert (counts == n_rows).all()
        assert set(oof[oof.layer == -1].model) == {"b1", "b2", "length"}
        primary = N_LAYERS // 2
        assert set(oof[oof.model == "shuffled"].layer) == {primary}
        avg = oof[oof.model == "avg_probe"]
        assert (avg.groupby(["layer", "item_id"]).pred.nunique() == 1).all()
        sweep = pd.read_parquet(base / "sweep.parquet")
        assert {"layer", "model", "spearman_row", "spearman_item", "r2_row", "r2_item", "sign_acc"} <= set(sweep.columns)
        assert set(sweep.model) == {"probe", "avg_probe", "b1", "b2", "shuffled", "length"}
        assert len(sweep[sweep.model == "probe"]) == N_LAYERS
        top = sweep[(sweep.model == "probe") & (sweep.layer == N_LAYERS - 1)].spearman_row.item()
        assert top > 0.7
        tert = pd.read_parquet(base / "tertiles.parquet")
        assert len(tert) == 3 and "spearman_row" in tert.columns


def test_run_train_primary_layer_from_config(tmp_path):
    cfg, run, _, _ = _fake_run(tmp_path, primary_layer=0)
    run_train(cfg, run)
    oof = pd.read_parquet(run.path / "probes" / "judgebench" / "oof.parquet")
    assert set(oof[oof.model == "shuffled"].layer) == {0}


def test_run_train_fits_only_configured_layers(tmp_path):
    cfg, run, _, _ = _fake_run(tmp_path, layers=[1, 2])
    run_train(cfg, run)
    sweep = pd.read_parquet(run.path / "probes" / "judgebench" / "sweep.parquet")
    assert set(sweep[sweep.model == "probe"].layer) == {1, 2}
    assert not (run.path / "probes" / "judgebench" / "layer_00_fold0.joblib").exists()


def test_run_train_primary_layer_not_in_layers_raises(tmp_path):
    cfg, run, _, _ = _fake_run(tmp_path, layers=[0, 2])  # primary = 3 // 2 = 1
    with pytest.raises(ValueError, match=r"primary layer 1 is not in probe.layers \[0, 2\]"):
        run_train(cfg, run)


def test_present_dataset_with_too_few_groups_raises(tmp_path):
    cfg, run, _, _ = _fake_run(tmp_path, n_rb=4)  # 2 groups < 3 splits
    with pytest.raises(ValueError, match=r"rewardbench: only 2 groups"):
        run_train(cfg, run)


# ---------------------------------------------------------------- gate, flags, generalization

def test_gate_pass_and_fail(synthetic):
    X, y, groups = synthetic(snr=3.0)
    gen = np.random.default_rng(0)
    good = gate(y + gen.normal(0, .1, len(y)), y * 0 + gen.normal(0, 1, len(y)), gen.normal(0, 1, len(y)), y, groups, 500, gen)
    assert good.passed
    bad = gate(gen.normal(0, 1, len(y)), y, y, y, groups, 500, gen)
    assert not bad.passed


def test_gpt_to_claude_excludes_shared_groups(two_split_table):
    train_idx, test_idx = gpt_to_claude_split(two_split_table)
    shared = set(two_split_table[two_split_table.meta_split == "claude"].group_key)
    assert shared.isdisjoint(set(two_split_table.loc[train_idx, "group_key"]))
    assert len(train_idx) == 3 * 2 and set(two_split_table.loc[test_idx, "meta_split"]) == {"claude"}
    assert len(test_idx) == 5 * 2


def _strict_json(path):
    def bad(c):
        raise ValueError(f"non-JSON constant {c}")
    return json.loads(path.read_text(), parse_constant=bad)


def test_gate_and_generalization_artifacts(tmp_path):
    cfg, run, _, _ = _fake_run(tmp_path, jb_splits=True)
    run_train(cfg, run)
    primary = N_LAYERS // 2
    probes = run.path / "probes"
    gate_json = _strict_json(probes / "gate.json")
    assert gate_json["dataset"] == "judgebench" and gate_json["layer"] == primary
    assert isinstance(gate_json["passed"], bool)
    for k in ("b1", "b2"):
        assert set(gate_json[k]) == {"mean", "lo", "hi", "n_valid"}
        assert set(gate_json["report_only"]["rewardbench"][k]) == {"mean", "lo", "hi", "n_valid"}
    assert isinstance(gate_json["report_only"]["rewardbench"]["passed"], bool)
    assert gate_json["passed"] == (gate_json["b1"]["lo"] > 0 and gate_json["b2"]["lo"] > 0)
    for ds in ("judgebench", "rewardbench"):
        assert set(_strict_json(probes / ds / "flags.json")) == {"precision", "recall", "auroc"}
    gen = pd.read_parquet(probes / "generalization.parquet")
    assert {"train", "test", "model", "spearman", "r2"} <= set(gen.columns)
    assert set(gen.model) == {"probe", "b1", "b2"}
    assert set(zip(gen.train, gen.test)) == {("judgebench", "rewardbench"), ("rewardbench", "judgebench"),
                                             ("judgebench-gpt", "judgebench-claude")}
    assert _strict_json(probes / "generalization.json")["skipped"] == []


def test_gate_and_generalization_skip_when_judgebench_absent(tmp_path):
    cfg, run, _, _ = _fake_run(tmp_path, datasets=["rewardbench"])
    run_train(cfg, run)
    gate_json = _strict_json(run.path / "probes" / "gate.json")
    assert gate_json["passed"] is False and gate_json["skipped"] == "judgebench not in run"
    assert "rewardbench" in gate_json["report_only"]
    assert not (run.path / "probes" / "judgebench").exists()
    gen = pd.read_parquet(run.path / "probes" / "generalization.parquet")
    assert len(gen) == 0
    assert len(_strict_json(run.path / "probes" / "generalization.json")["skipped"]) == 3
