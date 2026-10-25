import json

import pytest

from positional_probe.config import load_config
from positional_probe.runs import PrecisionMismatchError, RunDir, StaleRunError


def test_stage_resume_and_stale_config(tmp_path):
    cfg = load_config("configs/tiny_test.yaml", {"output_dir": str(tmp_path)})
    run = RunDir(cfg)
    run.write_metadata({"model": "m", "quant": "none", "dtype": "bfloat16"})
    run.mark_done("extract")
    assert run.stage_done("extract")
    cfg2 = load_config("configs/tiny_test.yaml", {"output_dir": str(tmp_path), "seed": 9})
    with pytest.raises(StaleRunError):
        RunDir(cfg2).stage_done("extract")
    assert RunDir(cfg2, force=True).stage_done("extract") is False


def test_precision_guard(tmp_path):
    cfg = load_config("configs/tiny_test.yaml", {"output_dir": str(tmp_path)})
    run = RunDir(cfg)
    run.write_metadata({"model": "m", "quant": "4bit", "dtype": "bfloat16"})
    with pytest.raises(PrecisionMismatchError):
        run.check_precision({"model": "m", "quant": "none", "dtype": "bfloat16"})
    run.check_precision({"model": "m", "quant": "4bit", "dtype": "bfloat16"})


def test_file_and_metadata(tmp_path):
    cfg = load_config("configs/tiny_test.yaml", {"output_dir": str(tmp_path)})
    run = RunDir(cfg)
    assert run.path == tmp_path / "tiny_test"
    f = run.file("a/b/c.txt")
    assert f.parent.is_dir()
    run.write_metadata({"model": "m", "quant": "none", "dtype": "float32"})
    meta = json.loads(run.file("metadata.json").read_text())
    for k in ("model", "quant", "dtype", "gpu", "package_version", "git_commit", "config_hash"):
        assert k in meta
    assert run.file("config.yaml").exists()


def test_metadata_records_model_shape(tmp_path):
    cfg = load_config("configs/tiny_test.yaml", {"output_dir": str(tmp_path)})
    run = RunDir(cfg)
    run.write_metadata({"model": "m", "quant": "none", "dtype": "float32", "n_layers": 2, "d_model": 16})
    meta = json.loads(run.file("metadata.json").read_text())
    assert meta["n_layers"] == 2 and meta["d_model"] == 16 and meta["model"] == "m"


def test_clear_done_removes_only_named_markers(tmp_path):
    run = RunDir(load_config("configs/tiny_test.yaml", {"output_dir": str(tmp_path)}))
    for s in ("extract", "train", "steer"):
        run.mark_done(s)
    run.clear_done(["train", "steer", "evaluate"])  # evaluate has no marker: ignored
    assert run.stage_done("extract") and not run.stage_done("train") and not run.stage_done("steer")
