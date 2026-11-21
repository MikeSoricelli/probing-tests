import re

import pytest

from positional_probe.cli import STAGES, main


def _record(monkeypatch, stage):
    seen = {}
    monkeypatch.setitem(STAGES, stage, lambda cfg, run: (seen.update(cfg=cfg, run=run), run.mark_done(stage)))
    return seen


def test_override_flags_map_to_config(monkeypatch, tmp_path):
    seen = _record(monkeypatch, "extract")
    main(["extract", "configs/tiny_test.yaml", "--limit", "4", "--model", "x/y", "--quant", "none",
          "--output-dir", str(tmp_path)])
    assert seen["cfg"].data.limit == 4 and seen["cfg"].model.name == "x/y"
    assert seen["cfg"].model.quant == "none" and seen["cfg"].output_dir == str(tmp_path)
    assert seen["run"].path == tmp_path / "tiny_test"


def test_layers_flag_parses_comma_separated_ints(monkeypatch, tmp_path):
    seen = _record(monkeypatch, "extract")
    assert main(["extract", "configs/tiny_test.yaml", "--layers", "0,1", "--output-dir", str(tmp_path)]) == 0
    assert seen["cfg"].probe.layers == [0, 1]


def test_done_stage_is_skipped_unless_forced(monkeypatch, tmp_path, capsys):
    calls = []
    monkeypatch.setitem(STAGES, "extract", lambda cfg, run: (calls.append(1), run.mark_done("extract")))
    args = ["extract", "configs/tiny_test.yaml", "--output-dir", str(tmp_path)]
    assert main(args) == 0 and main(args) == 0
    assert len(calls) == 1 and "skip extract: already done" in capsys.readouterr().out
    assert main(args + ["--force"]) == 0
    assert len(calls) == 2


def test_stale_run_returns_nonzero_with_force_hint(monkeypatch, tmp_path, capsys):
    monkeypatch.setitem(STAGES, "extract", lambda cfg, run: run.mark_done("extract"))
    base = ["extract", "configs/tiny_test.yaml", "--output-dir", str(tmp_path)]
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
    # config change, then forcing train alone: extract's outputs belong to the old config
    assert main(["train", *base, "--limit", "4", "--force"]) != 0
    assert calls == [] and "extract" in capsys.readouterr().err
    assert main(["run", *base, "--limit", "4"]) == 0
    assert calls == ["extract", "train", "steer", "evaluate"]


def test_single_stage_refused_when_upstream_missing(monkeypatch, tmp_path, capsys):
    calls = []
    _fake_stages(monkeypatch, calls)
    assert main(["steer", "configs/tiny_test.yaml", "--output-dir", str(tmp_path)]) != 0
    assert calls == [] and "extract" in capsys.readouterr().err


def test_rerunning_a_stage_invalidates_later_stages(monkeypatch, tmp_path):
    calls = []
    _fake_stages(monkeypatch, calls)
    base = ["configs/tiny_test.yaml", "--output-dir", str(tmp_path)]
    assert main(["run", *base]) == 0
    calls.clear()
    assert main(["extract", *base, "--force"]) == 0
    assert calls == ["extract"]
    for s in ("train", "steer", "evaluate"):
        assert not (tmp_path / "tiny_test" / "stages" / f"{s}.done").exists()
    calls.clear()
    assert main(["run", *base]) == 0
    assert calls == ["train", "steer", "evaluate"]


def test_run_chains_stages_in_order(monkeypatch, tmp_path):
    order = []
    for stage in STAGES:
        monkeypatch.setitem(STAGES, stage, lambda cfg, run, s=stage: (order.append(s), run.mark_done(s)))
    monkeypatch.setattr("positional_probe.cli.build_report", lambda path: order.append("report"))
    assert main(["run", "configs/tiny_test.yaml", "--output-dir", str(tmp_path)]) == 0
    assert order == ["extract", "train", "steer", "evaluate", "report"]


def test_report_subcommand_needs_only_run_dir(monkeypatch, tmp_path):
    seen = []
    monkeypatch.setattr("positional_probe.cli.build_report", lambda path: seen.append(path))
    assert main(["report", str(tmp_path)]) == 0
    assert seen == [tmp_path]


SECTIONS = ["1. Data", "2. Targets", "3. Layer sweep", "4. Gate", "5. Diagnostics", "6. Flags",
            "7. Generalization", "8. Steering"]


@pytest.mark.network
@pytest.mark.parametrize("layers", [None, "1"], ids=["all-layers", "primary-only"])
def test_end_to_end_tiny(tmp_path, layers):
    args = ["run", "configs/tiny_test.yaml", "--limit", "12", "--output-dir", str(tmp_path)]
    if layers:
        args += ["--layers", layers]
    assert main(args) == 0
    run = tmp_path / "tiny_test"
    for f in ["logits.parquet", "targets.parquet", "probes/gate.json", "steering/selected.json",
              "evaluate/verdicts.json", "report.md"]:
        assert (run / f).exists(), f
    mtime = (run / "logits.parquet").stat().st_mtime
    assert main(args) == 0                                                     # resumes: nothing recomputed
    assert (run / "logits.parquet").stat().st_mtime == mtime

    if layers:
        assert sorted(p.name for p in (run / "activations" / "last").glob("layer_*.npy")) == ["layer_01.npy"]
    report = (run / "report.md").read_text()
    bodies = dict(re.findall(r"^## (.+?)\n(.*?)(?=^## |\Z)", report, flags=re.S | re.M))
    assert list(bodies) == SECTIONS
    for title, body in bodies.items():
        assert body.strip() and "not run" not in body, f"section {title!r} has no real content:\n{body}"


# ---------------------------------------------------------------- final-review fixes

def test_layers_flag_is_deduplicated_and_sorted(monkeypatch, tmp_path):
    seen = _record(monkeypatch, "extract")
    assert main(["extract", "configs/tiny_test.yaml", "--layers", "1,0,1", "--output-dir", str(tmp_path)]) == 0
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
    monkeypatch.setitem(STAGES, "extract", bad)
    assert main(["extract", "configs/tiny_test.yaml", "--output-dir", str(tmp_path)]) == 1
    assert "primary layer 1" in capsys.readouterr().err


def test_precision_mismatch_is_a_clean_exit(monkeypatch, tmp_path, capsys):
    from positional_probe.runs import PrecisionMismatchError

    def bad(cfg, run):
        raise PrecisionMismatchError("run recorded vs loaded (model/quant/dtype): {'quant': ('8bit', 'none')}")
    monkeypatch.setitem(STAGES, "extract", bad)
    assert main(["extract", "configs/tiny_test.yaml", "--output-dir", str(tmp_path)]) == 1
    err = capsys.readouterr().err
    assert "quant" in err and "extract" in err


@pytest.mark.network
def test_forced_extract_rewrites_provenance(tmp_path):
    import json

    import yaml

    from positional_probe.config import config_hash, load_config
    base = ["extract", "configs/tiny_test.yaml", "--output-dir", str(tmp_path)]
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
