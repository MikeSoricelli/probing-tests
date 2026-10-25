import json

import pandas as pd
import pytest

from positional_probe.sweep import Setting, _resolve, plan_settings, select_settings

RESULT_COLUMNS = ["dataset", "fold", "item_id", "run", "direction", "seed", "mode", "layer", "alpha",
                  "logit_x", "logit_y", "label_mass"]


def test_plan_settings_gate_fail_reduced(cfg):
    s = plan_settings(False, cfg)
    assert {(x.direction, x.mode) for x in s} == {("mean_diff", "fixed"), ("random", "fixed")}
    assert {(x.direction, x.mode) for x in plan_settings(True, cfg)} >= {("ridge", "gated"), ("mean_diff", "gated")}


def test_plan_settings_crosses_offsets_alphas_and_seeds(cfg):
    s = plan_settings(True, cfg)
    n_off, n_alpha = len(cfg.steer.layer_offsets), len(cfg.steer.alphas)
    assert len(s) == (4 + cfg.steer.n_random) * n_off * n_alpha
    assert {x.seed for x in s if x.direction == "random"} == set(range(cfg.steer.n_random))
    assert {x.mode for x in s if x.direction == "random"} == {"fixed"}


def test_resolve_drops_layers_that_were_not_extracted():
    settings = [Setting("mean_diff", 0, "fixed", off, 1.0) for off in (-4, 0, 4)]
    assert {r[3] for r in _resolve(settings, 5, 12, list(range(12)))} == {1, 5, 9}
    assert {r[3] for r in _resolve(settings, 5, 12, [5, 9])} == {5, 9}
    assert {r[3] for r in _resolve(settings, 1, 2, [1])} == {1}  # clipped offsets collapse onto layer 1


def test_selection_ignores_reporting_folds_and_respects_constraints(synthetic_results):
    res, targets, items, cfg = synthetic_results(
        # alpha=2 gives |p|=0 but label_mass collapses; alpha=1 gives |p|=0.5 with healthy mass;
        # on reporting folds alpha=3 would look best — must not be chosen
    )
    sel = select_settings(res, targets, items, cfg)
    assert sel[("judgebench", "mean_diff", 0, "fixed")]["alpha"] == 1.0
    assert sel[("judgebench", "mean_diff", 0, "fixed")]["layer"] == 5
    assert sel[("judgebench", "mean_diff", 0, "fixed")]["infeasible"] is False


def test_selection_rewardbench_accuracy_constraint(synthetic_results_rb):
    res, targets, items, cfg = synthetic_results_rb()   # alpha=1 lowers |p| but drops accuracy 10pp
    sel = select_settings(res, targets, items, cfg)
    assert sel[("rewardbench", "mean_diff", 0, "fixed")]["alpha"] == 0.0
    assert sel[("rewardbench", "mean_diff", 0, "fixed")]["infeasible"] is True


@pytest.mark.network
def test_run_steer_end_to_end(tmp_path):
    from positional_probe.config import load_config
    from positional_probe.extract import run_extract
    from positional_probe.probe import run_train
    from positional_probe.runs import RunDir
    from positional_probe.sweep import run_steer

    cfg = load_config("configs/tiny_test.yaml", {"output_dir": str(tmp_path)})
    run = RunDir(cfg)
    run_extract(cfg, run)
    run_train(cfg, run)
    gate_path = run.path / "probes" / "gate.json"
    gate = json.loads(gate_path.read_text())
    gate_path.write_text(json.dumps({**gate, "passed": True}))  # exercise the full (gated, ridge) grid
    run_steer(cfg, run)

    res = pd.read_parquet(run.path / "steering" / "results.parquet")
    assert list(res.columns) == RESULT_COLUMNS
    ref = res[res.direction == "none"]
    assert (ref.alpha == 0.0).all() and (ref.layer == -1).all() and (ref.seed == -1).all()
    assert not ((res.direction != "none") & (res.alpha == 0.0)).any()
    for ds in res.dataset.unique():
        table = pd.read_parquet(run.path / "probes" / ds / "table.parquet")
        expected = set(zip(table.item_id, table.run))
        assert set(zip(ref[ref.dataset == ds].item_id, ref[ref.dataset == ds].run)) == expected
        assert len(ref[ref.dataset == ds]) == len(expected)
        steered = res[(res.dataset == ds) & (res.direction != "none")]
        assert steered.groupby(["direction", "seed", "mode", "layer", "alpha"]).size().eq(len(expected)).all()
    assert {"ridge", "mean_diff", "random"} <= set(res.direction)
    assert {"fixed", "gated"} <= set(res["mode"])

    sel = json.loads((run.path / "steering" / "selected.json").read_text())
    expected_keys = {f"{d}|{dr}|{s}|{m}" for d, dr, s, m in
                     res[res.direction != "none"][["dataset", "direction", "seed", "mode"]]
                     .drop_duplicates().itertuples(index=False)}
    assert set(sel) == expected_keys
    for v in sel.values():
        assert set(v) == {"layer", "alpha", "infeasible"}
        assert isinstance(v["layer"], int) and isinstance(v["alpha"], float)
        assert isinstance(v["infeasible"], bool)
    assert run.stage_done("steer")


# ---------------------------------------------------------------- final-review fixes

def test_every_shipped_config_plans_a_nonzero_alpha():
    from pathlib import Path

    from positional_probe.config import load_config
    paths = sorted(Path("configs").glob("*.yaml"))
    assert paths
    for p in paths:
        assert any(s.alpha != 0 for s in plan_settings(True, load_config(p))), p


def test_run_steer_rejects_grid_without_nonzero_alpha(tmp_path):
    from positional_probe.config import load_config
    from positional_probe.runs import RunDir
    from positional_probe.sweep import run_steer

    cfg = load_config("configs/tiny_test.yaml", {"output_dir": str(tmp_path), "steer.alphas": [0]})
    with pytest.raises(ValueError, match="steer.alphas"):
        run_steer(cfg, RunDir(cfg))


def test_chunk_write_is_atomic(tmp_path, monkeypatch):
    from positional_probe.sweep import _write_parquet_atomic

    target = tmp_path / "chunk.parquet"
    df = pd.DataFrame({"a": [1, 2]})
    real = pd.DataFrame.to_parquet

    def broken(self, path, *a, **kw):  # a disconnect mid-write: partial bytes, then failure
        open(path, "wb").write(b"PAR1 partial")
        raise OSError("disconnected")

    monkeypatch.setattr(pd.DataFrame, "to_parquet", broken)
    with pytest.raises(OSError):
        _write_parquet_atomic(df, target)
    assert not target.exists()  # resume will recompute this chunk instead of reading a broken file
    monkeypatch.setattr(pd.DataFrame, "to_parquet", real)
    _write_parquet_atomic(df, target)
    pd.testing.assert_frame_equal(pd.read_parquet(target), df)
