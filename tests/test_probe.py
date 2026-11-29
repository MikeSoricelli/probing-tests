import json

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from conftest import write_v2_run
from positional_probe import probe
from positional_probe.metrics import auroc
from positional_probe.probe import b1_features, b2_features, fit_logistic, make_folds, pool_table, run_train
from positional_probe.targets import DropBudgetError

GRID = [float(c) for c in np.logspace(-4, 2, 7)]


def _planted(n=400, d=64, pos_rate=0.1, snr=3.0, seed=0):
    """Rows in pairs (one group per pair); pos_rate of rows are positive, at most one per pair."""
    g = np.random.default_rng(seed)
    n_pairs = n // 2
    groups = np.repeat(np.arange(n_pairs), 2)
    y = np.zeros(n, dtype=int)
    pos_pairs = g.choice(n_pairs, int(n * pos_rate), replace=False)
    y[2 * pos_pairs + g.integers(0, 2, len(pos_pairs))] = 1
    u = g.normal(size=d)
    u /= np.linalg.norm(u)
    X = g.normal(size=(n, d)) + snr * y[:, None] * u
    strata = np.zeros(n_pairs, bool)
    strata[pos_pairs] = True
    return X, y, groups, strata


def _oof(X, y, groups, folds):
    score = np.full(len(y), np.nan)
    for k in np.unique(folds):
        te = folds == k
        score[te] = fit_logistic(X[~te], y[~te], groups[~te], GRID).predict_proba(X[te])[:, 1]
    return score


# ---------------------------------------------------------------- folds and fitting

@pytest.mark.parametrize("seed", range(5))
def test_folds_keep_pairs_and_spread_positives(seed):
    g = np.random.default_rng(seed)
    pair_groups = np.repeat([f"g{i}" for i in range(25)], 2)  # 50 pairs, two per group_key
    strata = np.zeros(50, bool)
    strata[2 * g.choice(25, 5, replace=False)] = True  # 5 positive pairs, in different groups
    folds = make_folds(pair_groups, strata, 5, np.random.default_rng(seed), dataset="pool")
    assert len(folds) == 50 and set(folds) == set(range(5))
    assert pd.Series(folds).groupby(pair_groups).nunique().max() == 1
    for k in range(5):
        assert strata[folds == k].sum() >= 1


def test_folds_deterministic_for_generator():
    groups, strata = np.arange(30) // 2, np.arange(30) % 4 == 0
    a = make_folds(groups, strata, 3, np.random.default_rng(7), dataset="pool")
    b = make_folds(groups, strata, 3, np.random.default_rng(7), dataset="pool")
    np.testing.assert_array_equal(a, b)


def test_too_few_groups_clear_error():                         # Review Focus 4
    with pytest.raises(ValueError, match=r"jb: only 3 groups"):
        make_folds(np.array([0, 0, 1, 1, 2, 2]), np.zeros(6, bool), 5, np.random.default_rng(0), dataset="jb")


def test_logistic_recovers_planted_direction():
    X, y, groups, strata = _planted()
    pair_folds = make_folds(np.unique(groups), strata, 5, np.random.default_rng(0), dataset="s")
    folds = pair_folds[groups]
    assert auroc(_oof(X, y, groups, folds), y) > 0.8
    y_shuf = np.random.default_rng(1).permutation(y)
    assert abs(auroc(_oof(X, y_shuf, groups, folds), y_shuf) - 0.5) < 0.1


@pytest.mark.parametrize("seed", range(3))
def test_inner_cv_no_twin_leak(seed):
    # twins share most of their activation; grouping must keep them in one inner fold
    g = np.random.default_rng(seed)
    X, y, groups, _ = _planted(n=160, d=10, pos_rate=0.2, snr=1.0, seed=seed)
    X = X + 3 * np.repeat(g.normal(size=(80, 10)), 2, axis=0)
    est = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=2000))
    ref = GridSearchCV(est, {"logisticregression__C": GRID}, scoring="roc_auc",
                       cv=StratifiedGroupKFold(min(5, len(np.unique(groups))))).fit(X, y, groups=groups)
    model = fit_logistic(X, y, groups, GRID)
    assert model.named_steps["logisticregression"].C == ref.best_params_["logisticregression__C"]
    np.testing.assert_allclose(model.decision_function(X), ref.best_estimator_.decision_function(X), rtol=1e-6)


def test_fit_logistic_skips_one_class_inner_folds_and_first_best_wins():
    # constant X: every C gives the same AUROC, so the first C wins; one group holds every positive,
    # so every inner fold has one class in validation or training and is skipped (never a crash)
    X = np.ones((26, 3))
    y = np.zeros(26, int)
    y[:6] = 1
    groups = np.concatenate([np.zeros(6, int), np.repeat(np.arange(1, 11), 2)])
    model = fit_logistic(X, y, groups, [0.1, 1.0, 10.0])
    assert model.named_steps["logisticregression"].C == 0.1


def test_fit_logistic_pipeline_and_pca():
    X, y, groups, _ = _planted(n=120, d=12, pos_rate=0.2)
    m = fit_logistic(X, y, groups, [1.0], pca_k=4)
    assert list(m.named_steps) == ["standardscaler", "pca", "logisticregression"]
    assert m.named_steps["pca"].n_components == 4
    lr = m.named_steps["logisticregression"]
    assert lr.class_weight == "balanced" and lr.max_iter == 2000
    assert list(fit_logistic(X, y, groups, [1.0]).named_steps) == ["standardscaler", "logisticregression"]


def test_baseline_features():
    d = np.array([1.5, -2.0])
    np.testing.assert_allclose(b1_features(d), [[1.5, 1.5], [-2.0, 2.0]])
    b2 = b2_features(d, [0.95, 0.9], [100, 200], [False, True], [500, 600], [10, -5])
    np.testing.assert_allclose(b2, [[1.5, 1.5, 0.95, 100, 0, 500, 10], [-2.0, 2.0, 0.9, 200, 1, 600, -5]])


# ---------------------------------------------------------------- run-folder tables

POOL_COLUMNS = ["row", "item_id", "run", "group_key", "dataset", "y", "slot_run", "d", "label_mass",
                "reasoning_tokens", "hit_limit", "n_prompt_tokens", "len_diff", "fold"]


def test_pool_table_rows_labels_and_folds(v2_run):
    cfg, run, data = v2_run(low_mass=("rb-chat", 2))
    t = pool_table(run)
    assert list(t.columns) == POOL_COLUMNS
    targets = data["targets"]
    kept = targets[(targets.role == "pool") & ~targets.dropped]
    assert len(kept) == 78 and len(t) == 2 * len(kept) and set(t.item_id) == set(kept.item_id)
    assert set(t.dataset) == {"rb-chat", "mt-bench"}
    # rows point at the right activation index entries
    m = t.merge(data["index"], on="row", suffixes=("", "_idx"))
    assert (m.item_id == m.item_id_idx).all() and (m.run == m.run_idx).all()
    # per-run label, d, slot and lengths
    tg, items = kept.set_index("item_id"), data["items"].set_index("item_id")
    for r in t.itertuples():
        assert r.y == (tg.y1[r.item_id] if r.run == 1 else tg.y2[r.item_id])
        assert r.d == pytest.approx(tg.d1[r.item_id] if r.run == 1 else tg.d2[r.item_id])
        assert r.slot_run == ("first" if r.d > 0 else "second")
        lx, ly = len(items.response_x[r.item_id]), len(items.response_y[r.item_id])
        assert r.len_diff == (lx - ly if r.run == 1 else ly - lx)
    assert t.y.sum() == kept.y1.sum() + kept.y2.sum() and t.y.dtype == bool
    # folds: one per pair and per group_key, every fold used, positives spread
    assert set(t.fold) == {0, 1, 2}
    assert t.groupby("group_key").fold.nunique().max() == 1
    assert (t.groupby("fold").y.sum() > 0).all()
    pd.testing.assert_frame_equal(t, pool_table(run))  # deterministic
    pd.testing.assert_frame_equal(t, pd.read_parquet(run.path / "probes" / "pool_table.parquet"))


def test_test_table_is_kept_judgebench_without_fold(v2_run):
    cfg, run, data = v2_run()
    t = probe.test_table(run)
    assert list(t.columns) == POOL_COLUMNS[:-1]
    assert set(t.dataset) == {"judgebench"} and len(t) == 2 * 20


def test_train_refuses_budget_breach(v2_run):
    cfg, run, _ = v2_run(low_mass=("mt-bench", 3))  # 3 of 40 pairs > 5%
    with pytest.raises(DropBudgetError, match=r"mt-bench.*label_mass"):
        run_train(cfg, run)
    assert not (run.path / "probes" / "sweep.json").exists()


def test_train_refuses_test_set_breach(v2_run):
    cfg, run, _ = v2_run(low_mass=("judgebench", 2))  # JudgeBench counts toward the budget too
    with pytest.raises(DropBudgetError, match=r"judgebench"):
        run_train(cfg, run)


def test_primary_layer_not_in_layers_raises(v2_run):
    cfg, run, _ = v2_run({"probe.layers": [0, 2]})  # primary = 3 // 2 = 1
    with pytest.raises(ValueError, match=r"primary layer 1 is not in probe.layers \[0, 2\]"):
        run_train(cfg, run)


# ---------------------------------------------------------------- run_train

N_LAYERS = 3


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    from positional_probe.config import load_config
    from positional_probe.runs import RunDir
    cfg = load_config("configs/tiny_test.yaml", {"output_dir": str(tmp_path_factory.mktemp("train")),
                                                 "probe.n_splits": 3})
    run = RunDir(cfg)
    write_v2_run(run.path, n_layers=N_LAYERS, n_pool=300, n_test=40)
    run_train(cfg, run)
    return cfg, run


def _strict_json(path):
    def bad(c):
        raise ValueError(f"non-JSON constant {c}")
    return json.loads(path.read_text(), parse_constant=bad)


def test_run_train_writes_artifacts(trained):
    cfg, run = trained
    probes = run.path / "probes"
    assert run.stage_done("train")
    t = pd.read_parquet(probes / "pool_table.parquet")
    for pos in ("pre", "readout"):
        for layer in range(N_LAYERS):
            oof = pd.read_parquet(probes / f"oof_{pos}_{layer:02d}.parquet")
            assert list(oof.columns) == ["row", "item_id", "run", "fold", "y", "score"]
            assert len(oof) == len(t) and oof.score.between(0, 1).all()
            pd.testing.assert_series_equal(oof.row, t.row)
            assert (oof.fold == t.fold).all() and (oof.y == t.y).all()
    for name in ("b1", "b2"):
        assert len(pd.read_parquet(probes / f"oof_{name}.parquet")) == len(t)
        assert hasattr(joblib.load(probes / f"final_{name}.joblib"), "predict_proba")
    # fold models only for the primary cell, plus the final probe
    assert sorted(p.name for p in probes.glob("fold_*.joblib")) == [f"fold_{k}_pre_01.joblib" for k in range(3)]
    assert sorted(p.name for p in probes.glob("final_*.joblib")) == ["final_b1.joblib", "final_b2.joblib",
                                                                     "final_pre_01.joblib"]


def test_sweep_json_contents(trained):
    cfg, run = trained
    sweep = _strict_json(run.path / "probes" / "sweep.json")
    t = pd.read_parquet(run.path / "probes" / "pool_table.parquet")
    assert sweep["primary"] == {"position": "pre", "layer": 1}
    assert sweep["positive_rate"] == pytest.approx(t.y.mean())
    folds_C = sweep["primary_fold_C"]
    assert len(folds_C) == 3 and set(folds_C) <= set(cfg.probe.C_grid)
    assert sweep["median_C"] == pytest.approx(float(np.median(folds_C)))
    final = joblib.load(run.path / "probes" / "final_pre_01.joblib")
    assert sweep["final_C"] == final.named_steps["logisticregression"].C in cfg.probe.C_grid
    cells = {(c["position"], c["layer"]): c for c in sweep["cells"]}
    assert set(cells) == {(p, l) for p in ("pre", "readout") for l in range(N_LAYERS)}
    for (pos, layer), c in cells.items():
        assert c["n_rows"] == len(t) and c["n_positive"] == int(t.y.sum())
        assert c["post_final_norm"] == (layer == N_LAYERS - 1)
        oof = pd.read_parquet(run.path / "probes" / f"oof_{pos}_{layer:02d}.parquet")
        assert c["auroc"] == pytest.approx(auroc(oof.score, oof.y))
        if (pos, layer) == ("pre", 1):
            assert c["fixed_C"] is False and c["C"] is None
        else:
            # each outer fold reuses the C the primary cell chose on that fold
            assert c["fixed_C"] is True and c["C"] == pytest.approx(folds_C) and c["C_source"] == "primary_fold"
    assert cells[("pre", 2)]["auroc"] > 0.8  # strong planted signal
    for name in ("b1", "b2"):
        assert set(sweep[name]) == {"auroc", "pr_auc"}


def test_primary_fold_models_carry_their_tuned_C(trained):
    cfg, run = trained
    sweep = _strict_json(run.path / "probes" / "sweep.json")
    fold_C = [joblib.load(run.path / "probes" / f"fold_{k}_pre_01.joblib").named_steps["logisticregression"].C
              for k in range(3)]
    assert fold_C == sweep["primary_fold_C"]


def test_secondary_cells_use_primary_fold_C(trained):
    cfg, run = trained
    sweep = _strict_json(run.path / "probes" / "sweep.json")
    t = pd.read_parquet(run.path / "probes" / "pool_table.parquet")
    X = np.load(run.path / "activations" / "readout" / "layer_00.npy")[t.row.to_numpy()].astype(np.float32)
    y, folds = t.y.to_numpy(), t.fold.to_numpy()
    expect = np.full(len(t), np.nan)
    for k in range(3):
        te = folds == k
        m = make_pipeline(StandardScaler(), LogisticRegression(C=sweep["primary_fold_C"][k], class_weight="balanced",
                                                               max_iter=2000)).fit(X[~te], y[~te])
        expect[te] = m.predict_proba(X[te])[:, 1]
    oof = pd.read_parquet(run.path / "probes" / "oof_readout_00.parquet")
    np.testing.assert_allclose(oof.score, expect, rtol=1e-6)
    cells = {(c["position"], c["layer"]): c for c in sweep["cells"]}
    assert cells[("readout", 0)]["C_source"] == "primary_fold" and cells[("pre", 1)]["C_source"] is None


# ---------------------------------------------------------------- gate and generalization

def _scores(n=400, seed=0):
    g = np.random.default_rng(seed)
    groups = np.repeat(np.arange(n // 2), 2)
    y = (g.random(n) < 0.3).astype(int)
    return g, groups, y


def test_gate_passes_only_when_both_lower_bounds_positive():
    g, groups, y = _scores()
    noise = lambda: g.normal(size=len(y))
    probe_s = 3.0 * y + noise()
    weak, strong = 0.5 * y + noise(), 3.0 * y + noise()
    res = probe.gate(probe_s, weak, strong, y, groups, 200, np.random.default_rng(0))
    assert res.vs_b1.lo > 0 and res.vs_b2.lo <= 0 and res.passed is False  # beats B1 but not B2
    res = probe.gate(probe_s, weak, 0.5 * y + noise(), y, groups, 200, np.random.default_rng(0))
    assert res.vs_b1.lo > 0 and res.vs_b2.lo > 0 and res.passed is True
    assert res.vs_b1.n_valid == 200


def test_loso_zero_positive_source_nan():
    g = np.random.default_rng(0)
    n = 120
    y = (g.random(n) < 0.3).astype(int)
    dataset = np.where(np.arange(n) % 3 == 0, "rb-chat", "mt-bench")
    y[dataset == "rb-chat"] = 0
    groups = np.arange(n) // 2
    X = g.normal(size=(n, 4)) + 2 * y[:, None]
    out = probe.leave_one_source_out(dataset, y, groups, {"probe": X, "b1": X[:, :2], "b2": X}, [1.0])
    assert out["rb-chat"]["n_positive"] == 0 and out["rb-chat"]["n_rows"] == 40
    for name in ("probe", "b1", "b2"):
        assert np.isnan(out["rb-chat"][name]["auroc"]) and np.isnan(out["rb-chat"][name]["pr_auc"])
    assert out["mt-bench"]["probe"]["auroc"] > 0.5 or np.isnan(out["mt-bench"]["probe"]["auroc"])


def test_loso_single_class_training_does_not_crash():
    n = 40
    y = np.zeros(n, int)
    y[:10] = 1
    dataset = np.where(y == 1, "a", "b")  # holding out "a" leaves no positives to train on
    X = np.random.default_rng(0).normal(size=(n, 3))
    out = probe.leave_one_source_out(dataset, y, np.arange(n), {"probe": X}, [1.0])
    assert np.isnan(out["a"]["probe"]["auroc"]) and out["a"]["n_positive"] == 10


def test_run_train_writes_gate_and_generalization(trained):
    cfg, run = trained
    gate = _strict_json(run.path / "probes" / "gate.json")
    assert isinstance(gate["passed"], bool)
    for k in ("vs_b1", "vs_b2"):
        assert set(gate[k]) == {"mean", "lo", "hi", "n_valid"} and gate[k]["n_valid"] >= 1
    jb = probe.test_table(run)
    assert gate["n_rows"] == len(jb) and gate["n_positive"] == int(jb.y.sum())
    assert gate["positive_rate"] == pytest.approx(jb.y.mean())
    for name in ("probe", "b1", "b2"):
        assert set(gate["judgebench"][name]) == {"auroc", "pr_auc"}
    assert set(gate["per_meta_split"]) == {"gpt"}
    assert set(gate["per_meta_split"]["gpt"]) == {"n_rows", "n_positive", "probe", "b1", "b2"}
    final = joblib.load(run.path / "probes" / "final_pre_01.joblib")
    X = probe._load_layer(run, "pre", 1, jb.row.to_numpy())
    assert gate["judgebench"]["probe"]["auroc"] == pytest.approx(
        auroc(final.predict_proba(X)[:, 1], jb.y.to_numpy().astype(int)))
    po = gate["pool_oof"]
    assert po["report_only"] is True and po["vs_b1"]["n_valid"] >= 1 and po["vs_b2"]["n_valid"] >= 1
    gen = _strict_json(run.path / "probes" / "generalization.json")
    pool = pd.read_parquet(run.path / "probes" / "pool_table.parquet")
    assert set(gen) == {"rb-chat", "mt-bench"}
    for ds, r in gen.items():
        sub = pool[pool.dataset == ds]
        assert r["n_rows"] == len(sub) and r["n_positive"] == int(sub.y.sum())
        assert set(r) == {"n_rows", "n_positive", "n_group_overlap_excluded", "probe", "b1", "b2"}
        assert set(r["probe"]) == {"auroc", "pr_auc"}


def test_gate_bootstrap_uses_at_least_n_boot(trained):
    cfg, run = trained
    gate = _strict_json(run.path / "probes" / "gate.json")
    assert gate["vs_b1"]["n_valid"] <= cfg.probe.n_boot
    assert gate["vs_b1"]["n_valid"] >= 0.9 * cfg.probe.n_boot


def test_gate_refuses_yield_run(v2_run):
    cfg, run, data = v2_run()
    tg = data["targets"].copy()
    test = tg.role == "test"
    for c in ("y1", "y2"):
        tg[c] = tg[c].astype("boolean")
        tg.loc[test, c] = pd.NA
    tg.to_parquet(run.path / "targets.parquet")
    with pytest.raises(ValueError, match="gate can't run on a yield run"):
        probe.run_gate_and_generalization(cfg, run)


def test_loso_excludes_training_rows_sharing_a_group_with_held_out_source():
    g = np.random.default_rng(0)
    n = 120
    dataset = np.where(np.arange(n) < 60, "a", "b")
    groups = np.arange(n) // 2
    groups[60:64] = groups[0:4]  # two questions appear in both sources
    y = (g.random(n) < 0.3).astype(int)
    X = g.normal(size=(n, 4)) + 2 * y[:, None]
    out = probe.leave_one_source_out(dataset, y, groups, {"probe": X}, [1.0])
    assert out["a"]["n_group_overlap_excluded"] == 4 and out["b"]["n_group_overlap_excluded"] == 4
    assert out["a"]["n_rows"] == 60
