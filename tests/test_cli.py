import re

import pandas as pd
import pytest

from positional_probe.cli import STAGES, main


def _record(monkeypatch, stage):
    seen = {}
    monkeypatch.setitem(STAGES, stage, lambda cfg, run: (seen.update(cfg=cfg, run=run), run.mark_done(stage)))
    return seen


def test_override_flags_map_to_config(monkeypatch, tmp_path):
    seen = _record(monkeypatch, "generate")
    main(["generate", "configs/tiny_test.yaml", "--limit", "4", "--model", "x/y", "--quant", "none",
          "--output-dir", str(tmp_path)])
    assert seen["cfg"].data.limit == 4 and seen["cfg"].model.name == "x/y"
    assert seen["cfg"].model.quant == "none" and seen["cfg"].output_dir == str(tmp_path)
    assert seen["run"].path == tmp_path / "tiny_test"


def test_layers_flag_parses_comma_separated_ints(monkeypatch, tmp_path):
    seen = _record(monkeypatch, "generate")
    assert main(["generate", "configs/tiny_test.yaml", "--layers", "0,1", "--output-dir", str(tmp_path)]) == 0
    assert seen["cfg"].probe.layers == [0, 1]


def test_done_stage_is_skipped_unless_forced(monkeypatch, tmp_path, capsys):
    calls = []
    monkeypatch.setitem(STAGES, "generate", lambda cfg, run: (calls.append(1), run.mark_done("generate")))
    args = ["generate", "configs/tiny_test.yaml", "--output-dir", str(tmp_path)]
    assert main(args) == 0 and main(args) == 0
    assert len(calls) == 1 and "skip generate: already done" in capsys.readouterr().out
    assert main(args + ["--force"]) == 0
    assert len(calls) == 2


def test_stale_run_returns_nonzero_with_force_hint(monkeypatch, tmp_path, capsys):
    monkeypatch.setitem(STAGES, "generate", lambda cfg, run: run.mark_done("generate"))
    base = ["generate", "configs/tiny_test.yaml", "--output-dir", str(tmp_path)]
    assert main(base) == 0
    assert main(base + ["--limit", "4"]) != 0  # different config hash, same run name
    assert "--force" in capsys.readouterr().err


def _fake_stages(monkeypatch, calls):
    for stage in STAGES:
        monkeypatch.setitem(STAGES, stage, lambda cfg, run, s=stage: (calls.append(s), run.mark_done(s)))
    monkeypatch.setattr("positional_probe.cli.build_report", lambda path: None)


def test_forced_stage_refused_when_upstream_not_current(monkeypatch, tmp_path, capsys):
    calls = []
    _fake_stages(monkeypatch, calls)
    base = ["configs/tiny_test.yaml", "--output-dir", str(tmp_path)]
    assert main(["run", *base]) == 0
    calls.clear()
    # config change, then forcing train alone: generate's outputs belong to the old config
    assert main(["train", *base, "--limit", "4", "--force"]) != 0
    assert calls == [] and "generate" in capsys.readouterr().err
    assert main(["run", *base, "--limit", "4"]) == 0
    assert calls == ["generate", "extract", "train", "steer", "evaluate"]


def test_single_stage_refused_when_upstream_missing(monkeypatch, tmp_path, capsys):
    calls = []
    _fake_stages(monkeypatch, calls)
    assert main(["steer", "configs/tiny_test.yaml", "--output-dir", str(tmp_path)]) != 0
    assert calls == [] and "generate" in capsys.readouterr().err


def test_rerunning_a_stage_invalidates_later_stages(monkeypatch, tmp_path):
    calls = []
    _fake_stages(monkeypatch, calls)
    base = ["configs/tiny_test.yaml", "--output-dir", str(tmp_path)]
    assert main(["run", *base]) == 0
    calls.clear()
    assert main(["generate", *base, "--force"]) == 0
    assert calls == ["generate"]
    for s in ("extract", "train", "steer", "evaluate"):
        assert not (tmp_path / "tiny_test" / "stages" / f"{s}.done").exists()
    calls.clear()
    assert main(["run", *base]) == 0
    assert calls == ["extract", "train", "steer", "evaluate"]


def test_run_chains_stages_in_order(monkeypatch, tmp_path):
    order = []
    for stage in STAGES:
        monkeypatch.setitem(STAGES, stage, lambda cfg, run, s=stage: (order.append(s), run.mark_done(s)))
    monkeypatch.setattr("positional_probe.cli.build_report", lambda path: order.append("report"))
    assert main(["run", "configs/tiny_test.yaml", "--output-dir", str(tmp_path)]) == 0
    assert order == ["generate", "extract", "train", "steer", "evaluate", "report"]


def test_report_subcommand_needs_only_run_dir(monkeypatch, tmp_path):
    seen = []
    monkeypatch.setattr("positional_probe.cli.build_report", lambda path: seen.append(path))
    assert main(["report", str(tmp_path)]) == 0
    assert seen == [tmp_path]


def test_stages_order():
    assert list(STAGES) == ["generate", "extract", "train", "steer", "evaluate"]


def test_stop_after_train_runs_through_train_then_reports(monkeypatch, tmp_path):
    order = []
    for stage in STAGES:
        monkeypatch.setitem(STAGES, stage, lambda cfg, run, s=stage: (order.append(s), run.mark_done(s)))
    monkeypatch.setattr("positional_probe.cli.build_report", lambda path: order.append("report"))
    assert main(["run", "configs/tiny_test.yaml", "--stop-after", "train", "--output-dir", str(tmp_path)]) == 0
    assert order == ["generate", "extract", "train", "report"]
    order.clear()  # resuming without the flag finishes the rest
    assert main(["run", "configs/tiny_test.yaml", "--output-dir", str(tmp_path)]) == 0
    assert order == ["steer", "evaluate", "report"]


def test_stop_after_rejects_unknown_stage(tmp_path):
    with pytest.raises(SystemExit):
        main(["run", "configs/tiny_test.yaml", "--stop-after", "report", "--output-dir", str(tmp_path)])


def test_generate_vllm_requires_engine(monkeypatch, tmp_path, capsys):
    calls = []
    monkeypatch.setattr("positional_probe.cli.generate_vllm", lambda *a, **k: calls.append(1))
    assert main(["generate-vllm", "configs/tiny_test.yaml", "--output-dir", str(tmp_path)]) == 1
    err = capsys.readouterr().err
    assert calls == [] and "--engine vllm" in err and "'hf'" in err


def test_run_with_vllm_engine_uses_generate_vllm(monkeypatch, tmp_path):
    order = []
    for stage in STAGES:
        monkeypatch.setitem(STAGES, stage, lambda cfg, run, s=stage: (order.append(s), run.mark_done(s)))
    monkeypatch.setattr("positional_probe.cli.build_report", lambda path: None)

    def fake_vllm(cfg, run, gpus, config_path, overrides, force=False):
        order.append(("vllm", gpus))
        run.mark_done("generate")
    monkeypatch.setattr("positional_probe.cli.generate_vllm", fake_vllm)
    monkeypatch.setattr("positional_probe.cli.run_sharded",
                        lambda name, cfg, run, *a, **k: (order.append((name, "sharded")), run.mark_done(name)))
    assert main(["run", "configs/tiny_test.yaml", "--engine", "vllm", "--gpus", "3",
                 "--output-dir", str(tmp_path)]) == 0
    assert order == [("vllm", 3), ("extract", "sharded"), "train", ("steer", "sharded"), "evaluate"]


def test_run_with_gpus_shards_only_shardable_stages(monkeypatch, tmp_path):
    order = []
    for stage in STAGES:
        monkeypatch.setitem(STAGES, stage, lambda cfg, run, s=stage: (order.append(s), run.mark_done(s)))
    monkeypatch.setattr("positional_probe.cli.build_report", lambda path: None)

    def fake_sharded(name, cfg, run, gpus, config_path, overrides, force=False):
        order.append((name, gpus))
        run.mark_done(name)
    monkeypatch.setattr("positional_probe.cli.run_sharded", fake_sharded)
    assert main(["run", "configs/tiny_test.yaml", "--gpus", "2", "--output-dir", str(tmp_path)]) == 0
    assert order == [("generate", 2), ("extract", 2), "train", ("steer", 2), "evaluate"]


def test_gpus_on_train_is_a_clean_error(tmp_path, capsys):
    assert main(["train", "configs/tiny_test.yaml", "--gpus", "2", "--output-dir", str(tmp_path)]) == 1
    assert "does not support --gpus" in capsys.readouterr().err


@pytest.mark.parametrize("exc_name", ["DropBudgetError", "ShardError"])
def test_stage_errors_are_clean_exits(monkeypatch, tmp_path, capsys, exc_name):
    from positional_probe import shard, targets
    exc = getattr(targets, exc_name, None) or getattr(shard, exc_name)

    def bad(cfg, run):
        raise exc("something specific went wrong")
    monkeypatch.setitem(STAGES, "generate", bad)
    assert main(["generate", "configs/tiny_test.yaml", "--output-dir", str(tmp_path)]) == 1
    assert "something specific went wrong" in capsys.readouterr().err


def _with_synthetic_positives(monkeypatch):
    """A random-weight model never flips a verdict (|p| << |c|), so no pair would ever be positive.

    Wrap extract's target computation to mark some kept pairs as primacy / recency positives, so probes,
    steering and evaluation see both classes and both slots. Only the labels are synthetic.
    """
    from positional_probe import extract
    real = extract.compute_targets

    def wrapped(logits, items, quality):
        t = real(logits, items, quality)
        kept = ~t["dropped"].to_numpy()
        rank = pd.Series(kept).cumsum().to_numpy()
        t["y1"] = kept & (rank % 3 == 0)
        t["y2"] = kept & (rank % 3 == 1)
        t["slot"] = pd.Series(["primacy" if a else "recency" if b else None for a, b in zip(t.y1, t.y2)],
                              dtype=object)
        return t
    monkeypatch.setattr(extract, "compute_targets", wrapped)


@pytest.mark.network
@pytest.mark.filterwarnings("ignore:The least populated class:UserWarning")  # tiny data, inner CV
def test_run_end_to_end_tiny(tmp_path, monkeypatch):
    _with_synthetic_positives(monkeypatch)
    args = ["run", "configs/tiny_test.yaml", "--output-dir", str(tmp_path)]
    assert main(args) == 0
    run = tmp_path / "tiny_test"
    for f in ["generations.parquet", "logits.parquet", "targets.parquet", "probes/gate.json",
              "steering/selected.json", "evaluate/verdicts.json", "report.md"]:
        assert (run / f).exists(), f
    report = (run / "report.md").read_text()
    assert "## 8. Steering" in report
    mtime = (run / "logits.parquet").stat().st_mtime
    assert main(args) == 0                                                     # resumes: nothing recomputed
    assert (run / "logits.parquet").stat().st_mtime == mtime


# ---------------------------------------------------------------- final-review fixes

def test_layers_flag_is_deduplicated_and_sorted(monkeypatch, tmp_path):
    seen = _record(monkeypatch, "generate")
    assert main(["generate", "configs/tiny_test.yaml", "--layers", "1,0,1", "--output-dir", str(tmp_path)]) == 0
    assert seen["cfg"].probe.layers == [0, 1]


@pytest.mark.parametrize("layers, message", [("", "empty"), (",", "empty"), ("-1,1", "outside")])
def test_bad_layers_flag_fails_before_any_stage(monkeypatch, tmp_path, capsys, layers, message):
    calls = []
    _fake_stages(monkeypatch, calls)
    assert main(["run", "configs/tiny_test.yaml", f"--layers={layers}", "--output-dir", str(tmp_path)]) == 1
    assert calls == [] and message in capsys.readouterr().err


def test_layers_without_primary_layer_fail_before_any_stage(monkeypatch, tmp_path, capsys):
    calls = []
    _fake_stages(monkeypatch, calls)
    import yaml
    raw = yaml.safe_load(open("configs/tiny_test.yaml"))
    raw["probe"]["primary_layer"] = 1
    cfg = tmp_path / "c.yaml"
    cfg.write_text(yaml.safe_dump(raw))
    assert main(["run", str(cfg), "--layers", "0", "--output-dir", str(tmp_path)]) == 1
    assert calls == [] and "primary layer 1" in capsys.readouterr().err


def test_layer_error_inside_a_stage_is_a_clean_exit(monkeypatch, tmp_path, capsys):
    from positional_probe.config import LayerSelectionError

    def bad(cfg, run):
        raise LayerSelectionError("probe.layers [0] does not include the primary layer 1")
    monkeypatch.setitem(STAGES, "generate", bad)
    assert main(["generate", "configs/tiny_test.yaml", "--output-dir", str(tmp_path)]) == 1
    assert "primary layer 1" in capsys.readouterr().err


def test_precision_mismatch_is_a_clean_exit(monkeypatch, tmp_path, capsys):
    from positional_probe.runs import PrecisionMismatchError

    def bad(cfg, run):
        raise PrecisionMismatchError("run recorded vs loaded (model/quant/dtype): {'quant': ('8bit', 'none')}")
    monkeypatch.setitem(STAGES, "generate", bad)
    assert main(["generate", "configs/tiny_test.yaml", "--output-dir", str(tmp_path)]) == 1
    err = capsys.readouterr().err
    assert "quant" in err and "generate" in err


@pytest.mark.network
def test_forced_rerun_rewrites_provenance(tmp_path):
    import json

    import yaml

    from positional_probe.config import config_hash, load_config
    base = ["run", "configs/tiny_test.yaml", "--stop-after", "extract", "--output-dir", str(tmp_path)]
    assert main(base + ["--limit", "4"]) == 0
    run = tmp_path / "tiny_test"
    meta_path = run / "metadata.json"
    meta = json.loads(meta_path.read_text())
    meta_path.write_text(json.dumps({**meta, "quant": "8bit"}))  # as if the old run was quantized
    assert main(base + ["--limit", "3", "--force"]) == 0
    new_cfg = load_config("configs/tiny_test.yaml", {"data.limit": 3, "output_dir": str(tmp_path)})
    meta = json.loads(meta_path.read_text())
    assert meta["config_hash"] == config_hash(new_cfg) and meta["quant"] == "none"
    assert yaml.safe_load((run / "config.yaml").read_text())["data"]["limit"] == 3


@pytest.mark.parametrize("exc_name", ["PrecisionMismatchError", "LayerSelectionError", "DropBudgetError"])
def test_yield_check_errors_are_clean_exits(monkeypatch, tmp_path, capsys, exc_name):
    import positional_probe.cli as cli
    from positional_probe import config, runs, targets
    exc = next(getattr(m, exc_name) for m in (runs, config, targets) if hasattr(m, exc_name))

    def bad(*a, **k):
        raise exc("yield went wrong")
    monkeypatch.setattr(cli, "yield_check", bad)
    assert main(["yield-check", "configs/tiny_test.yaml", "--output-dir", str(tmp_path)]) == 1
    err = capsys.readouterr().err
    assert "error" in err and "yield went wrong" in err and "Traceback" not in err
