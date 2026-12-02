import json

import numpy as np
import pandas as pd
import pytest

from conftest import write_v2_run
from positional_probe import diagnostics, probe
from positional_probe.metrics import auroc
from positional_probe.probe import fit_logistic, oof_scores, pool_table, run_train

N_LAYERS = 3


def _strict_json(path):
    def bad(c):
        raise ValueError(f"non-JSON constant {c}")
    return json.loads(path.read_text(), parse_constant=bad)


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    from positional_probe.config import load_config
    from positional_probe.runs import RunDir
    cfg = load_config("configs/tiny_test.yaml", {"output_dir": str(tmp_path_factory.mktemp("diag")),
                                                 "probe.n_splits": 3, "probe.pca_k": [2, 4, 64],
                                                 "probe.n_boot": 50})
    run = RunDir(cfg)
    write_v2_run(run.path, n_layers=N_LAYERS, n_pool=300, n_test=40)
    run_train(cfg, run)
    return cfg, run


def _primary_oof(run, cfg):
    cell = f"{cfg.probe.primary_position}_{probe.primary_layer(cfg, run):02d}"
    return pd.read_parquet(run.path / "probes" / f"oof_{cell}.parquet")


# ---------------------------------------------------------------- matched / tertiles

def test_matched_sample_balanced():
    g = np.random.default_rng(0)
    n = 300
    dataset = np.where(np.arange(n) % 2, "a", "b")
    y = g.random(n) < np.where(dataset == "a", 0.2, 0.4)
    abs_c = g.uniform(0, 3, n)
    score = g.random(n) + y
    out = diagnostics.matched_auroc(score, y, abs_c, dataset, np.random.default_rng(1))
    assert set(out["matched"]["n_pairs"]) == {"a", "b"}
    for ds in ("a", "b"):
        assert out["matched"]["n_pairs"][ds] == min(int(y[dataset == ds].sum()), int((~y[dataset == ds]).sum()))
    assert out["matched"]["auroc"] > 0.6
    assert len(out["tertiles"]) == 3
    assert sum(t["n"] for t in out["tertiles"]) == n
    assert out["tertiles"][0]["abs_c_lo"] <= out["tertiles"][0]["abs_c_hi"] <= out["tertiles"][1]["abs_c_hi"]


def test_matched_sample_picks_nearest_abs_c_without_replacement():
    y = np.array([1, 1, 0, 0, 0], bool)
    abs_c = np.array([1.0, 2.0, 1.1, 2.1, 5.0])
    sel = diagnostics.matched_indices(y, abs_c, np.array(["a"] * 5), np.random.default_rng(0))
    assert sorted(sel) == [0, 1, 2, 3]  # 5.0 never matched; each negative used at most once


# ---------------------------------------------------------------- learning curve

def test_learning_curve_monotone_n(trained):
    cfg, run = trained
    lc = diagnostics.learning_curve(cfg, run)
    assert list(lc.columns) == ["frac", "n_pos_rows", "pool_oof_auroc", "judgebench_auroc", "n_scored"]
    assert list(lc.frac) == cfg.probe.curve_fracs
    assert (lc.n_pos_rows.diff().dropna() >= 0).all()
    full = _primary_oof(run, cfg)
    assert lc.pool_oof_auroc.iloc[-1] == pytest.approx(auroc(full.score, full.y))
    assert lc.n_pos_rows.iloc[-1] == int(full.y.sum())


def test_learning_curve_groups_nested(trained):
    cfg, run = trained
    pool = pd.read_parquet(run.path / "probes" / "pool_table.parquet")
    sets = [set(diagnostics.curve_groups(cfg, pool.group_key.unique(), f)) for f in cfg.probe.curve_fracs]
    for a, b in zip(sets, sets[1:]):
        assert a <= b
    assert len(sets[-1]) == pool.group_key.nunique()


# ---------------------------------------------------------------- PCA

def test_pca_fit_inside_fold(trained):
    cfg, run = trained
    pool = pd.read_parquet(run.path / "probes" / "pool_table.parquet")
    X = probe._load_layer(run, "pre", 1, pool.row.to_numpy())
    y, groups, folds = pool.y.to_numpy().astype(int), pool.group_key.to_numpy(), pool.fold.to_numpy()
    _, models = oof_scores(lambda a, b, c: fit_logistic(a, b, c, cfg.probe.C_grid, pca_k=2), X, y, groups, folds)
    for k, m in zip(np.unique(folds), models):
        assert m[1].n_samples_ == int((folds != k).sum())


def test_pca_probe_rows_and_skips(trained):
    cfg, run = trained
    out = diagnostics.pca_probe(cfg, run)
    assert list(out.columns) == ["k", "pool_oof_auroc", "judgebench_auroc", "n_scored", "note"]
    assert list(out.k) == [2, 4, 64]
    ok, skipped = out[out.k < 8], out[out.k == 64].iloc[0]  # d_model is 8
    assert ok.pool_oof_auroc.notna().all() and ok.note.isna().all()
    assert np.isnan(skipped.pool_oof_auroc) and "skipped" in skipped.note


# ---------------------------------------------------------------- shuffled / length

def test_shuffled_labels_move_pairs_together(trained):
    cfg, run = trained
    pool = pd.read_parquet(run.path / "probes" / "pool_table.parquet")
    y = diagnostics.shuffle_pair_labels(pool, np.random.default_rng(0))
    before = pool.pivot(index="item_id", columns="run", values="y")
    tmp = pool.assign(y=y).pivot(index="item_id", columns="run", values="y")
    orig = {tuple(r) for r in before.to_numpy()}
    assert {tuple(r) for r in tmp.to_numpy()} <= orig
    assert sorted(map(tuple, tmp.to_numpy().tolist())) == sorted(map(tuple, before.to_numpy().tolist()))
    assert (y != pool.y.to_numpy()).any()


def test_shuffled_control_near_chance_and_length_only_keys(trained):
    cfg, run = trained
    d = _strict_json(run.path / "probes" / "diagnostics.json")
    assert abs(d["shuffled"]["auroc"] - 0.5) < 0.2
    assert set(d["length_only"]) == {"pool", "n_scored", "judgebench"}


# ---------------------------------------------------------------- run_train output

def test_run_train_writes_diagnostics_json(trained):
    cfg, run = trained
    d = _strict_json(run.path / "probes" / "diagnostics.json")
    assert set(d) == {"tertiles", "matched", "shuffled", "length_only", "learning_curve", "pca", "eps_sensitivity"}
    assert len(d["tertiles"]) == 3 and set(d["tertiles"][0]) == {"tertile", "abs_c_lo", "abs_c_hi", "n", "auroc"}
    assert set(d["matched"]) == {"n_pairs", "auroc"} and set(d["matched"]["n_pairs"]) == {"rb-chat", "mt-bench"}
    assert [r["frac"] for r in d["learning_curve"]] == cfg.probe.curve_fracs
    assert [r["k"] for r in d["pca"]] == [2, 4, 64]
    assert d["pca"][2]["pool_oof_auroc"] is None  # skipped, NaN -> null
    assert {r["eps"] for r in d["eps_sensitivity"]} == set(cfg.quality.eps_grid)
    assert {r["dataset"] for r in d["eps_sensitivity"]} == {"rb-chat", "mt-bench", "judgebench"}


def test_planted_probe_beats_length_only(trained):
    cfg, run = trained
    d = _strict_json(run.path / "probes" / "diagnostics.json")
    assert d["length_only"]["pool"] < _primary_oof(run, cfg).pipe(lambda o: auroc(o.score, o.y))


# ---------------------------------------------------------------- NaN safety and PCA size limit

def test_unscorable_fold_gives_nan_not_exception(trained):
    import dataclasses
    cfg, run = trained
    tiny = dataclasses.replace(cfg, probe=dataclasses.replace(cfg.probe, curve_fracs=[0.02, 1.0]))
    lc = diagnostics.learning_curve(tiny, run)  # one group: the other folds are empty or train on one class
    assert np.isnan(lc.pool_oof_auroc.iloc[0]) and lc.n_scored.iloc[0] < lc.n_scored.iloc[-1]
    assert lc.n_scored.iloc[-1] == len(_primary_oof(run, cfg))
    assert np.isfinite(lc.pool_oof_auroc.iloc[-1])


def test_auc_nan_when_any_score_nonfinite():
    assert np.isnan(diagnostics._auc(np.array([0.1, np.nan, 0.9]), np.array([0, 1, 1])))
    assert diagnostics._auc(np.array([0.1, 0.5, 0.9]), np.array([0, 0, 1])) == 1.0


def test_pca_skip_uses_inner_training_size(v2_run):
    cfg, run, _ = v2_run({"probe.pca_k": [10]}, n_pool=120, n_test=20, d_model=300)
    pool_table(run)
    t = pd.read_parquet(run.path / "probes" / "pool_table.parquet")
    y, groups, folds = t.y.to_numpy().astype(int), t.group_key.to_numpy(), t.fold.to_numpy()
    inner = diagnostics._min_inner_train(y, groups, folds)
    outer = min(int((folds != k).sum()) for k in np.unique(folds))
    assert inner < outer
    import dataclasses
    band = (inner + outer) // 2  # passes the outer-size check, would fail PCA.fit inside the inner CV
    cfg2 = dataclasses.replace(cfg, probe=dataclasses.replace(cfg.probe, pca_k=[inner - 1, band]))

    out = diagnostics.pca_probe(cfg2, run)
    assert pd.isna(out.note.iloc[0]) and np.isfinite(out.pool_oof_auroc.iloc[0])
    assert "skipped" in out.note.iloc[1]
