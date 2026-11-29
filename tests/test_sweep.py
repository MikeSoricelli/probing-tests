import json

import numpy as np
import pandas as pd
import pytest
from conftest import write_v2_run

from positional_probe.config import load_config
from positional_probe.sweep import (BASELINE, RESULT_COLUMNS, Setting, best_random, plan_settings, run_jobs,
                                    select_settings, setting_id, steering_sets)

TINY = "hf-internal-testing/tiny-random-LlamaForCausalLM"


def _cfg(**overrides):
    return load_config("configs/tiny_test.yaml", overrides)


# ---------------------------------------------------------------- sets

def _pool_targets(n_per_fold, n_folds=5, dropped_every=0):
    rows = []
    for f in range(n_folds):
        for i in range(n_per_fold):
            rows.append({"item_id": f"p{f}-{i:04d}", "fold": f,
                         "dropped": bool(dropped_every and i % dropped_every == 0)})
    return pd.DataFrame(rows)


def test_sets_disjoint_and_sized():
    cfg = _cfg(**{"steer.selection_folds": [0, 1], "steer.reporting_folds": [2, 3, 4],
                  "steer.selection_n": 150, "steer.reporting_pool_n": 300})
    pool = _pool_targets(200, dropped_every=7)
    test = pd.DataFrame({"item_id": [f"jb{i}" for i in range(50)], "dropped": [i % 5 == 0 for i in range(50)]})
    sets = steering_sets(pool, test, cfg)
    assert set(sets) == {"selection", "report_pool", "report_test"}
    assert len(sets["selection"]) == 150 and len(sets["report_pool"]) == 300
    assert sets["report_test"] == sorted(test.item_id[~test.dropped])
    fold = pool.set_index("item_id").fold
    dropped = set(pool.item_id[pool.dropped])
    assert set(fold[sets["selection"]]) <= {0, 1} and set(fold[sets["report_pool"]]) <= {2, 3, 4}
    assert not (set(sets["selection"]) | set(sets["report_pool"])) & dropped
    all_ids = [i for s in sets.values() for i in s]
    assert len(all_ids) == len(set(all_ids))
    assert steering_sets(pool, test, cfg) == sets  # seeded

    small = steering_sets(_pool_targets(10), test, cfg)  # fewer than requested: all available
    assert len(small["selection"]) == 20 and len(small["report_pool"]) == 30


# ---------------------------------------------------------------- settings

def test_plan_full_grid_count():
    cfg = _cfg(**{"steer.alphas": [0, 1, 2, 4, 8], "steer.n_random": 2})
    full = plan_settings(True, [12, 16, 20], cfg)
    assert len(full) == 6 * 3 * 4 == 72
    assert {(s.direction, s.seed, s.mode) for s in full} == {
        ("slot", 0, "fixed"), ("slot", 0, "gated"), ("detection", 0, "fixed"), ("detection", 0, "gated"),
        ("random", 0, "fixed"), ("random", 1, "fixed")}
    assert {s.layer for s in full} == {12, 16, 20} and {s.alpha for s in full} == {1.0, 2.0, 4.0, 8.0}
    reduced = plan_settings(False, [12, 16, 20], cfg)
    assert len(reduced) == 3 * 3 * 4
    assert {(s.direction, s.mode) for s in reduced} == {("slot", "fixed"), ("random", "fixed")}


def test_setting_ids_are_unique_and_baseline_named():
    cfg = _cfg(**{"steer.alphas": [-1, 0, 0.5, 1]})
    ids = [setting_id(s) for s in plan_settings(True, [0, 1], cfg)]
    assert len(ids) == len(set(ids)) and setting_id(BASELINE) == "hf-unsteered"


def test_every_shipped_config_plans_a_nonzero_alpha():
    from pathlib import Path
    paths = sorted(Path("configs").glob("*.yaml"))
    assert paths
    for p in paths:
        assert plan_settings(True, [0], load_config(p)), p


def test_run_steer_rejects_grid_without_nonzero_alpha(tmp_path):
    from positional_probe.runs import RunDir
    from positional_probe.sweep import run_steer

    cfg = _cfg(output_dir=str(tmp_path), **{"steer.alphas": [0]})
    with pytest.raises(ValueError, match="steer.alphas"):
        run_steer(cfg, RunDir(cfg))


# ---------------------------------------------------------------- selection (synthetic results)

N_PAIRS = 40


def _rows(setting, *, pc=0.5, wrong=0, mass=0.95, rtok=100, hit=0.0, set_="selection", n=N_PAIRS, prefix="s"):
    """Results for one setting. Gold is X. The first round(pc*n) pairs are consistent (X wins both orders,
    except the first `wrong` of them, where Y wins both); the rest are primacy-driven (first slot wins).
    The first round(hit*2n) rows hit the generation limit."""
    n_cons, out, k = round(pc * n), [], 0
    for i in range(n):
        if i < n_cons:
            d1, d2 = (-1.0, 1.0) if i < wrong else (1.0, -1.0)
        else:
            d1, d2 = 1.0, 1.0
        for run, d in ((1, d1), (2, d2)):
            lx, ly = (d, 0.0) if run == 1 else (0.0, d)  # run 1: d = x - y; run 2: d = y - x
            out.append({"item_id": f"{prefix}{i:03d}", "run": run, "set": set_, "setting_id": setting_id(setting),
                        "direction": setting.direction, "seed": setting.seed, "mode": setting.mode,
                        "layer": setting.layer, "alpha": setting.alpha, "logit_x": lx, "logit_y": ly,
                        "label_mass": mass, "reasoning_tokens": rtok, "hit_limit": k < round(hit * 2 * n),
                        "written_agrees": True, "fallback": False})
            k += 1
    return out


def _results(*specs):
    return pd.DataFrame([r for setting, kw in specs for r in _rows(setting, **kw)], columns=RESULT_COLUMNS)


def _items(n=N_PAIRS, prefix="s"):
    return pd.DataFrame({"item_id": [f"{prefix}{i:03d}" for i in range(n)], "gold": "X"})


def _targets(items):
    return items[["item_id"]].assign(dropped=False)


SEL_CFG = {"probe.n_boot": 300}


def _select(res, items=None):
    items = _items() if items is None else items
    return select_settings(res, _targets(items), items, _cfg(**SEL_CFG))


def test_selection_respects_constraints():
    res = _results((BASELINE, {}),
                   (Setting("slot", 0, "fixed", 16, 4.0), {"pc": 0.95, "hit": 0.15}),  # best PC, +15 pp hit_limit
                   (Setting("slot", 0, "fixed", 16, 2.0), {"pc": 0.8, "hit": 0.05}),
                   (Setting("slot", 0, "fixed", 12, 1.0), {"pc": 0.6}))
    sel = _select(res)
    assert sel[("slot", 0, "fixed")]["layer"] == 16 and sel[("slot", 0, "fixed")]["alpha"] == 2.0
    assert sel[("slot", 0, "fixed")]["pc"] == pytest.approx(0.8)


@pytest.mark.parametrize("bad", [{"mass": 0.8},              # label mass < 0.9 x unsteered
                                 {"rtok": 40},               # reasoning tokens < 0.5 x unsteered
                                 {"wrong": 20}])             # consistent but wrong: accuracy falls
def test_each_constraint_rejects(bad):
    res = _results((BASELINE, {}), (Setting("detection", 0, "gated", 16, 8.0), {"pc": 0.95, **bad}),
                   (Setting("detection", 0, "gated", 16, 1.0), {"pc": 0.7}))
    assert _select(res)[("detection", 0, "gated")]["alpha"] == 1.0


def test_no_feasible_setting_is_none():
    res = _results((BASELINE, {}), (Setting("slot", 0, "gated", 16, 8.0), {"pc": 0.9, "mass": 0.5}))
    assert _select(res)[("slot", 0, "gated")] is None


def test_ties_prefer_smaller_alpha_then_layer():
    res = _results((BASELINE, {}), (Setting("slot", 0, "fixed", 20, 2.0), {"pc": 0.7}),
                   (Setting("slot", 0, "fixed", 16, 4.0), {"pc": 0.7}), (Setting("slot", 0, "fixed", 12, 2.0), {"pc": 0.7}))
    got = _select(res)[("slot", 0, "fixed")]
    assert (got["layer"], got["alpha"]) == (12, 2.0)


def test_accuracy_skips_pairs_without_gold():
    items = _items()
    items.loc[:19, "gold"] = None  # the wrong pairs below have no gold, so accuracy cannot fall
    res = _results((BASELINE, {}), (Setting("slot", 0, "fixed", 16, 8.0), {"pc": 0.95, "wrong": 20}))
    assert _select(res, items)[("slot", 0, "fixed")]["alpha"] == 8.0


def test_selection_rows_must_match_baseline():
    res = _results((BASELINE, {}), (Setting("slot", 0, "fixed", 16, 2.0), {"n": N_PAIRS - 1}))
    with pytest.raises(ValueError, match="hf-unsteered"):
        _select(res)


def test_best_random_from_selection_set():
    r0, r1 = Setting("random", 0, "fixed", 16, 2.0), Setting("random", 1, "fixed", 16, 2.0)
    res = _results((BASELINE, {}), (r0, {"pc": 0.6}), (r1, {"pc": 0.7}),
                   # on a reporting set seed 0 looks better; selection must not look at it
                   (BASELINE, {"set_": "report_pool", "prefix": "r"}),
                   (r0, {"pc": 1.0, "set_": "report_pool", "prefix": "r"}),
                   (r1, {"pc": 0.5, "set_": "report_pool", "prefix": "r"}))
    items = pd.concat([_items(), _items(prefix="r")], ignore_index=True)
    sel = _select(res, items)
    assert sel[("random", 1, "fixed")]["pc"] == pytest.approx(0.7)
    assert best_random(sel) == 1
    sel[("random", 1, "fixed")] = None
    assert best_random(sel) == 0
    sel[("random", 0, "fixed")] = None
    assert best_random(sel) is None


# ---------------------------------------------------------------- resume

def test_resume_skips_done_chunks(tmp_path):
    from positional_probe.runs import RunDir

    cfg = _cfg(output_dir=str(tmp_path))
    run = RunDir(cfg)
    s = Setting("slot", 0, "fixed", 1, 1.0)
    jobs = [("selection", ["a", "b"], BASELINE), ("selection", ["a", "b"], s), ("report_test", ["c"], BASELINE)]
    calls = []

    def compute(set_name, ids, setting):
        calls.append((set_name, setting_id(setting)))
        return pd.DataFrame(_rows(setting, n=len(ids), set_=set_name), columns=RESULT_COLUMNS)

    out_dir = run.path / "steering"
    first = run_jobs(run, out_dir, jobs, compute)
    assert len(calls) == 3 and len(first) == 2 * (2 + 2 + 1)
    assert (out_dir / "selection" / f"{setting_id(s)}.parquet").exists()
    again = run_jobs(run, out_dir, jobs, compute)
    assert len(calls) == 3  # every chunk was reused
    pd.testing.assert_frame_equal(first, again)

    side = out_dir / "selection" / f"{setting_id(s)}.json"
    side.write_text(json.dumps({"config_hash": "old"}))  # written under another config: recomputed
    (out_dir / "report_test" / "hf-unsteered.json").unlink()  # interrupted before the sidecar: recomputed
    run_jobs(run, out_dir, jobs, compute)
    assert calls[3:] == [("selection", setting_id(s)), ("report_test", "hf-unsteered")]


def test_upstream_change_invalidates_chunks(tmp_path):
    from positional_probe.runs import RunDir

    run = RunDir(_cfg(output_dir=str(tmp_path)))
    run.file("probes/sweep.json").write_text(json.dumps({"final_C": 1.0}))
    jobs = [("selection", ["a"], BASELINE), ("selection", ["a"], Setting("slot", 0, "fixed", 1, 1.0))]
    calls = []

    def compute(set_name, ids, setting):
        calls.append(setting_id(setting))
        return pd.DataFrame(_rows(setting, n=len(ids), set_=set_name), columns=RESULT_COLUMNS)

    out_dir = run.path / "steering"
    run_jobs(run, out_dir, jobs, compute)
    run_jobs(run, out_dir, jobs, compute)
    assert len(calls) == 2
    run.file("probes/sweep.json").write_text(json.dumps({"final_C": 0.1}))  # train --force, same config hash
    run_jobs(run, out_dir, jobs, compute)
    assert len(calls) == 4


def test_selection_and_reporting_folds_must_be_disjoint():
    cfg = _cfg(**{"steer.selection_folds": [0, 1], "steer.reporting_folds": [1, 2]})
    with pytest.raises(ValueError, match="disjoint"):
        steering_sets(_pool_targets(5), pd.DataFrame({"item_id": ["jb"], "dropped": [False]}), cfg)


def _report_shards(run, setting_ids, n=2):
    from positional_probe.shard import write_chunk
    meta = {"model": TINY, "quant": "none", "dtype": "float32", "engine": "hf", "config_hash": run.hash}
    for k in range(n):
        rows = [r for sid in setting_ids
                for r in _rows(Setting("slot", 0, "fixed", 1, float(sid[-1])), n=1, set_="report_pool",
                               prefix=f"k{k}-")]
        write_chunk(run, "steer-report", k, n, pd.DataFrame(rows, columns=RESULT_COLUMNS), meta)


def test_merge_report_refuses_settings_not_in_selection(tmp_path):
    from positional_probe.runs import RunDir
    from positional_probe.shard import ShardError
    from positional_probe.sweep import merge_steer_report

    cfg = _cfg(output_dir=str(tmp_path))
    run = RunDir(cfg)
    current = setting_id(Setting("slot", 0, "fixed", 1, 2.0))
    run.file("steering/selected.json").write_text(json.dumps({
        "settings": {"slot|0|fixed": {"layer": 1, "alpha": 2.0, "pc": 0.5, "setting_id": current},
                     "slot|0|gated": None},
        "sets": {"selection": 1, "report_pool": 2, "report_test": 0}}))
    pd.DataFrame(columns=RESULT_COLUMNS).to_parquet(run.file("steering/results_select.parquet"))
    _report_shards(run, ["a1"])  # shards from an older selection (alpha 1)
    with pytest.raises(ShardError, match="selected.json"):
        merge_steer_report(cfg, run, 2)
    assert not run.stage_done("steer")
    _report_shards(run, ["a2"])
    merge_steer_report(cfg, run, 2)
    assert run.stage_done("steer")


def test_prepare_round_clears_shards_after_upstream_change(tmp_path):
    from positional_probe.runs import RunDir
    from positional_probe.sweep import prepare_steer_round

    run = RunDir(_cfg(output_dir=str(tmp_path)))
    run.file("probes/gate.json").write_text(json.dumps({"passed": True}))
    prep = prepare_steer_round("steer-report")
    prep(run.cfg, run)
    chunk = run.file("shards/steer-report/shard_00-of-02.parquet")
    chunk.write_text("x")
    prep(run.cfg, run)
    assert chunk.exists()  # nothing upstream changed
    run.file("steering/selected.json").write_text("{}")  # a new selection: round-2 shards are stale
    prep(run.cfg, run)
    assert not chunk.exists()


def test_selected_json_written_atomically(tmp_path, monkeypatch):
    import positional_probe.sweep as sweep
    from positional_probe.runs import RunDir

    run = RunDir(_cfg(output_dir=str(tmp_path)))
    target = run.file("steering/selected.json")
    target.write_text('{"old": true}')
    monkeypatch.setattr(sweep.os, "replace", lambda *a: (_ for _ in ()).throw(OSError("disconnected")))
    with pytest.raises(OSError):
        sweep._write_json_atomic(target, {"new": True})
    assert json.loads(target.read_text()) == {"old": True} and list(target.parent.iterdir()) == [target]


def test_chunk_write_is_atomic(tmp_path, monkeypatch):
    from positional_probe.shard import _write_parquet_atomic

    target = tmp_path / "chunk.parquet"
    df = pd.DataFrame({"a": [1, 2]})
    real = pd.DataFrame.to_parquet

    def broken(self, path, *a, **kw):  # a disconnect mid-write: partial bytes, then failure
        with open(path, "wb") as f:
            f.write(b"PAR1 partial")
        raise OSError("disconnected")

    monkeypatch.setattr(pd.DataFrame, "to_parquet", broken)
    with pytest.raises(OSError):
        _write_parquet_atomic(df, target)
    assert not target.exists()
    monkeypatch.setattr(pd.DataFrame, "to_parquet", real)
    _write_parquet_atomic(df, target)
    pd.testing.assert_frame_equal(pd.read_parquet(target), df)


# ---------------------------------------------------------------- directions (synthetic run, CPU)

@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    from positional_probe.probe import run_train
    from positional_probe.runs import RunDir

    cfg = _cfg(output_dir=str(tmp_path_factory.mktemp("steerdirs")), **{"probe.n_splits": 5, "probe.n_boot": 20})
    run = RunDir(cfg)
    write_v2_run(run.path, n_layers=3, n_pool=300, n_test=20)
    run_train(cfg, run)
    return cfg, run


def test_item_directions_use_own_fold_and_whole_pool(trained):
    import joblib

    from positional_probe.probe import _load_layer
    from positional_probe.steer import projection_std
    from positional_probe.steer_dirs import build_directions, item_directions

    cfg, run = trained
    bank = build_directions(cfg, run, [0, 1, 2])
    pool = pd.read_parquet(run.file("probes/pool_table.parquet"))
    row = pool.iloc[0]
    d = item_directions(cfg, run, row.item_id, bank=bank)
    assert d["scope"] == int(row.fold)
    jb = item_directions(cfg, run, "jb-0", bank=bank)
    assert jb["scope"] == "pool"

    # s is the projection std of that fold's training rows at that layer
    train = pool[pool.fold != row.fold]
    for layer in (0, 2):
        u, s = d["directions"][layer]["detection"]
        assert s == pytest.approx(projection_std(_load_layer(run, "pre", layer, train.row.to_numpy()), u), rel=1e-5)
        assert np.linalg.norm(u) == pytest.approx(1.0)
    # random directions: one vector per seed, shared across layers and scopes
    r = d["directions"][0]["random-0"][0]
    assert np.allclose(r, d["directions"][2]["random-0"][0]) and np.allclose(r, jb["directions"][1]["random-0"][0])
    assert not np.allclose(d["directions"][0]["detection"][0], jb["directions"][0]["detection"][0])

    # gated P-hat: the primary fold model on the run's cached unsteered pre activation
    model = joblib.load(run.file(f"probes/fold_{int(row.fold)}_pre_01.joblib"))
    X = _load_layer(run, "pre", 1, np.array([row.row]))
    assert d["p_hat"][int(row.run)] == pytest.approx(float(model.predict_proba(X)[0, 1]), rel=1e-6)
    final = joblib.load(run.file("probes/final_pre_01.joblib"))
    from positional_probe.probe import test_table
    jt = test_table(run)
    jrow = jt[(jt.item_id == "jb-0") & (jt.run == 1)].iloc[0]
    X = _load_layer(run, "pre", 1, np.array([jrow.row]))
    assert jb["p_hat"][1] == pytest.approx(float(final.predict_proba(X)[0, 1]), rel=1e-6)
    assert bank.sidedness in ("primacy", "recency", "two-sided")
    assert set(d["sign"].values()) <= {-1, 1}


def test_signs_and_delta(trained):
    from positional_probe.steer import delta_vector
    from positional_probe.steer_dirs import build_directions

    cfg, run = trained
    bank = build_directions(cfg, run, [1])
    iid = "jb-3"
    d = bank.item(iid)
    for direction, seed, mode in (("slot", 0, "gated"), ("detection", 0, "fixed"), ("random", 0, "fixed")):
        s = Setting(direction, seed, mode, 1, 2.0)
        name = f"random-{seed}" if direction == "random" else direction
        u, sd = d["directions"][1][name]
        sign = d["sign"][2] if direction == "slot" else -1
        want = delta_vector(mode, 2.0, sd, u, sign, d["p_hat"][2] if mode == "gated" else None)
        np.testing.assert_allclose(bank.delta(iid, 2, s), want, rtol=1e-6)


def test_two_sided_sign_follows_slot_probe(trained):
    from positional_probe.steer import push_sign
    from positional_probe.steer_dirs import build_directions

    cfg, run = trained
    bank = build_directions(cfg, run, [1], sidedness="two-sided")
    runs = bank.runs
    assert runs.slot_p.notna().all()
    assert (runs.sign == [push_sign("two-sided", p) for p in runs.slot_p]).all()
    one = build_directions(cfg, run, [1], sidedness="primacy")
    assert (one.runs.sign == -1).all() and one.runs.slot_p.isna().all()


def test_slot_fallback_recorded(trained):
    from positional_probe.steer import all_runs_slot_direction
    from positional_probe.probe import _load_layer
    from positional_probe.steer_dirs import build_directions

    cfg, run = trained
    big = load_config("configs/tiny_test.yaml", {"output_dir": cfg.output_dir, "probe.n_splits": 5,
                                                  "probe.n_boot": 20, "steer.slot_min": 10**6})
    bank = build_directions(big, run, [1])
    assert all(bank.fallback.values())
    pool = pd.read_parquet(run.file("probes/pool_table.parquet"))
    u, _ = bank.item("jb-0")["directions"][1]["slot"]
    want = all_runs_slot_direction(_load_layer(run, "pre", 1, pool.row.to_numpy()), pool.slot_run.to_numpy())
    np.testing.assert_allclose(u, want, rtol=1e-6)
    assert not any(build_directions(cfg, run, [1]).fallback.values())


# ---------------------------------------------------------------- sharded rounds (CLI)

def test_sharded_steer_runs_two_rounds(tmp_path, monkeypatch):
    import positional_probe.cli as cli
    from positional_probe.runs import RunDir

    cfg = _cfg(output_dir=str(tmp_path))
    run = RunDir(cfg)
    order = []
    monkeypatch.setattr(cli, "launch_workers", lambda stage, *a: order.append(("launch", stage)))
    monkeypatch.setitem(cli.SHARDABLE, "steer-select", (None, lambda c, r, n: order.append(("merge-select", n))))
    monkeypatch.setitem(cli.SHARDABLE, "steer-report", (None, lambda c, r, n: (
        order.append(("merge-report", n)), r.mark_done("steer"))))
    cli.run_sharded("steer", cfg, run, 2, "configs/tiny_test.yaml", {})
    assert order == [("launch", "steer-select"), ("merge-select", 2), ("launch", "steer-report"),
                     ("merge-report", 2)]
    assert run.stage_done("steer")


def test_steer_accepts_gpus_and_workers_registered():
    import positional_probe.cli as cli
    assert {"steer-select", "steer-report"} <= set(cli.SHARDABLE)
    assert cli.ROUNDS["steer"] == ["steer-select", "steer-report"]


def test_force_clears_steer_chunks(tmp_path, monkeypatch):
    import positional_probe.cli as cli
    from positional_probe.runs import RunDir

    cfg = _cfg(output_dir=str(tmp_path))
    run = RunDir(cfg)
    for stage in ("generate", "extract", "train"):
        run.mark_done(stage)
    for rel in ("steering/selection/x.parquet", "shards/steer-select/shard_00-of-02.parquet",
                "shards/steer-report/shard_00-of-02.parquet"):
        run.file(rel).write_text("old")
    monkeypatch.setitem(cli.STAGES, "steer", lambda c, r: r.mark_done("steer"))
    cli.run_stage("steer", cfg, run, force=True)
    assert not (run.path / "steering").exists()
    assert not (run.path / "shards" / "steer-select").exists() and not (run.path / "shards" / "steer-report").exists()


# ---------------------------------------------------------------- end to end (tiny model)

def _tiny_trained(root, name="tiny_test"):
    """A synthetic run folder shaped like the tiny model (2 layers, d_model 16), trained, gate forced to pass."""
    from positional_probe.probe import run_train
    from positional_probe.runs import RunDir

    cfg = _cfg(output_dir=str(root), name=name, **{
        "probe.n_splits": 3, "probe.n_boot": 20, "steer.selection_folds": [0], "steer.reporting_folds": [1, 2],
        "steer.selection_n": 3, "steer.reporting_pool_n": 2, "generate.max_new_tokens": 6,
        "generate.batch_size": 4, "model.batch_size": 4})
    run = RunDir(cfg)
    write_v2_run(run.path, n_layers=2, d_model=16, n_pool=300, n_test=6)
    meta = json.loads((run.path / "metadata.json").read_text())
    (run.path / "metadata.json").write_text(json.dumps({**meta, "model": TINY}))
    run_train(cfg, run)
    gate_path = run.path / "probes" / "gate.json"
    gate_path.write_text(json.dumps({**json.loads(gate_path.read_text()), "passed": True}))  # full grid
    return cfg, run


@pytest.mark.network
def test_run_steer_end_to_end(tmp_path):
    from positional_probe.sweep import run_steer

    cfg, run = _tiny_trained(tmp_path)
    targets = pd.read_parquet(run.file("targets.parquet"))
    n_test = int(((targets.role == "test") & ~targets.dropped).sum())
    run_steer(cfg, run)

    res = pd.read_parquet(run.path / "steering" / "results.parquet")
    assert list(res.columns) == RESULT_COLUMNS
    base = res[res.setting_id == "hf-unsteered"]
    assert (base.alpha == 0).all() and (base.direction == "none").all()
    assert base.groupby("set").item_id.nunique().to_dict() == {"selection": 3, "report_pool": 2,
                                                              "report_test": n_test}
    assert not ((res.setting_id != "hf-unsteered") & (res.alpha == 0)).any()  # alpha 0 reuses the baseline
    sel_rows = res[res.set == "selection"]
    assert sel_rows.setting_id.nunique() == 1 + 5 * 2 * 1  # baseline + 5 combos x layers {0, 1} x alphas {1} (0 is the baseline)
    assert (sel_rows.groupby("setting_id").size() == 6).all()  # both orders of 3 pairs
    assert set(res.direction) >= {"slot", "detection", "random"} and set(res["mode"]) >= {"fixed", "gated"}
    assert res.label_mass.between(0, 1).all() and res.reasoning_tokens.notna().all()

    sel = json.loads((run.path / "steering" / "selected.json").read_text())
    assert set(sel["settings"]) == {"slot|0|fixed", "slot|0|gated", "detection|0|fixed", "detection|0|gated",
                                    "random|0|fixed"}
    for key, v in sel["settings"].items():
        rep = res[(res.set != "selection") & (res.setting_id != "hf-unsteered")
                  & (res.direction + "|" + res.seed.astype(str) + "|" + res["mode"] == key)]
        if v is None:
            assert rep.empty
        else:
            assert set(rep.layer) == {v["layer"]} and set(rep.alpha) == {v["alpha"]}
            assert set(rep.set) == {"report_pool", "report_test"}
    assert {"best_random", "sidedness", "fallback", "cosines"} <= set(sel)
    assert run.stage_done("steer")

    mtime = (run.path / "steering" / "results.parquet").stat().st_mtime_ns
    chunk = next((run.path / "steering" / "selection").glob("slot-*.parquet"))
    chunk_mtime = chunk.stat().st_mtime_ns
    run_steer(cfg, run)  # resume: every chunk reused
    assert chunk.stat().st_mtime_ns == chunk_mtime
    pd.testing.assert_frame_equal(pd.read_parquet(run.path / "steering" / "results.parquet"), res)
    assert (run.path / "steering" / "results.parquet").stat().st_mtime_ns >= mtime

    sweep_path = run.path / "probes" / "sweep.json"  # as if train --force rewrote the probes (same config hash)
    sweep_path.write_text(json.dumps({**json.loads(sweep_path.read_text()), "rerun": 1}))
    run_steer(cfg, run)
    assert chunk.stat().st_mtime_ns != chunk_mtime  # regenerated, not reused


@pytest.mark.network
def test_sharded_steer_matches_unsharded(tmp_path):
    from positional_probe.sweep import (merge_steer_report, merge_steer_select, run_steer, run_steer_report,
                                        run_steer_select)

    cfg_u, run_u = _tiny_trained(tmp_path / "u")
    run_steer(cfg_u, run_u)
    cfg, run = _tiny_trained(tmp_path / "s")
    for k in (0, 1):
        run_steer_select(cfg, run, shard=(k, 2))
    merge_steer_select(cfg, run, 2)
    assert not run.stage_done("steer")
    for k in (0, 1):
        run_steer_report(cfg, run, shard=(k, 2))
    merge_steer_report(cfg, run, 2)
    assert run.stage_done("steer")

    key = ["set", "setting_id", "item_id", "run"]
    a = pd.read_parquet(run_u.path / "steering" / "results.parquet").sort_values(key).reset_index(drop=True)
    b = pd.read_parquet(run.path / "steering" / "results.parquet").sort_values(key).reset_index(drop=True)
    pd.testing.assert_frame_equal(a[key], b[key])
    np.testing.assert_allclose(a[["logit_x", "logit_y"]], b[["logit_x", "logit_y"]], atol=1e-3)
    shard_items = [set(pd.read_parquet(run.path / "shards" / "steer-select" / f"shard_0{k}-of-02.parquet").item_id)
                   for k in (0, 1)]
    assert not shard_items[0] & shard_items[1]  # both runs of an item stay in one shard
    assert (json.loads((run_u.path / "steering" / "selected.json").read_text())
            == json.loads((run.path / "steering" / "selected.json").read_text()))


@pytest.mark.network
def test_steerer_hit_limit_means_cut_by_the_limit(tmp_path, monkeypatch):
    import positional_probe.sweep as sweep

    cfg, run = _tiny_trained(tmp_path)
    ctx = sweep._context(cfg, run)
    ids = ctx.sets["selection"][:2]

    def fake_generate(model, tok, prompts, *a, **k):  # every generation is cut at max_new_tokens
        return [("x Final verdict: Response Fox" if i % 2 == 0 else "rambling", 16, True)
                for i in range(len(prompts))]

    monkeypatch.setattr(sweep, "generate_hf", fake_generate)
    out = sweep.Steerer(cfg, run, ctx.bank, ctx.items)("selection", ids, BASELINE)
    assert out.hit_limit.tolist() == [i % 2 == 1 for i in range(len(out))]
