import json

import pandas as pd
import pytest
import yaml

from positional_probe.config import config_hash, load_config
from positional_probe.runs import RunDir
from positional_probe.shard import (
    ShardError, _yaml_dict, chunk_path, launch_workers, merge_chunks, shard_items, write_chunk)

META = {"model": "m", "quant": "none", "dtype": "bfloat16", "engine": "hf", "config_hash": "abc", "gpu": "A100"}


@pytest.fixture
def run(tmp_path):
    return RunDir(load_config("configs/tiny_test.yaml", {"output_dir": str(tmp_path)}))


def _chunks(run, ks, n=4, **meta):
    for k in ks:
        write_chunk(run, "generate", k, n, pd.DataFrame({"item_id": [f"i{k}"], "run": [1]}),
                    {**META, "config_hash": run.hash, **meta})


def test_shards_partition():
    ids = [f"i{j}" for j in range(23)]
    toks = [(j * 7) % 11 for j in range(23)]
    shards = [shard_items(ids, toks, 4, k) for k in range(4)]
    assert sorted(sum(shards, [])) == sorted(ids)
    assert sum(len(s) for s in shards) == len(ids)  # pairwise disjoint
    assert shards == [shard_items(ids, toks, 4, k) for k in range(4)]  # deterministic


def test_shards_balance_longest_first():
    s0, s1 = (shard_items(["a", "b", "c", "d"], [10, 9, 2, 1], 2, k) for k in (0, 1))
    assert s0 == ["a", "c"] and s1 == ["b", "d"]


def test_chunk_path(run):
    assert chunk_path(run, "generate", 1, 4) == run.path / "shards" / "generate" / "shard_01-of-04.parquet"


def test_merge_refuses_missing(run):
    _chunks(run, [0, 1, 3])
    with pytest.raises(ShardError, match=r"\[2\]"):
        merge_chunks(run, "generate", 4)


def test_merge_refuses_mismatched_meta(run):
    _chunks(run, [0, 1, 2])
    _chunks(run, [3], dtype="float16")
    with pytest.raises(ShardError, match="dtype"):
        merge_chunks(run, "generate", 4)


def test_merge_allows_different_gpu_and_records_it(run):
    _chunks(run, [0, 1, 2])
    _chunks(run, [3], gpu="H100")
    df = merge_chunks(run, "generate", 4)
    assert len(df) == 4
    rec = json.loads((run.path / "metadata.json").read_text())
    assert rec["shards"]["generate"] == ["A100", "A100", "A100", "H100"]


def test_launch_skips_done_shards(run, monkeypatch, tmp_path):
    import positional_probe.shard as shard

    _chunks(run, [1], n=3)
    calls = []

    class FakePopen:
        def __init__(self, cmd, env=None):
            calls.append((cmd, env))

        def wait(self):
            return 0

    monkeypatch.setattr(shard.subprocess, "Popen", FakePopen)
    launch_workers("generate", "configs/tiny_test.yaml", 3, {"output_dir": str(tmp_path)})
    assert [c[0][-1] for c in calls] == ["0/3", "2/3"]
    assert [c[1]["CUDA_VISIBLE_DEVICES"] for c in calls] == ["0", "2"]
    assert calls[0][0][0] == shard.sys.executable
    assert (run.path / "shards" / "generate" / "config.yaml").exists()


def test_launch_reports_failed_workers(run, monkeypatch, tmp_path):
    import positional_probe.shard as shard

    class FakePopen:
        def __init__(self, cmd, env=None):
            self.k = int(cmd[-1].split("/")[0])

        def wait(self):
            return 1 if self.k == 1 else 0

    monkeypatch.setattr(shard.subprocess, "Popen", FakePopen)
    with pytest.raises(ShardError, match=r"\[1\]"):
        launch_workers("generate", "configs/tiny_test.yaml", 2, {"output_dir": str(tmp_path)})


def test_resolved_config_round_trips(tmp_path):
    overrides = {"output_dir": str(tmp_path), "model.quant": "4bit", "data.limit": 5, "probe.layers": [3, 8]}
    cfg = load_config("configs/tiny_test.yaml", overrides)
    out = tmp_path / "resolved.yaml"
    out.write_text(yaml.safe_dump(_yaml_dict(cfg), sort_keys=False))
    back = load_config(out)
    assert back == cfg and config_hash(back) == config_hash(cfg)
    assert back.yield_ == cfg.yield_


@pytest.mark.network
def test_sharded_merge_equals_unsharded(tmp_path):
    from positional_probe.generate import merge_generate, run_generate

    key = ["item_id", "run", "setting"]
    base = load_config("configs/tiny_test.yaml", {"output_dir": str(tmp_path / "a"), "name": "u"})
    run_u = RunDir(base)
    run_generate(base, run_u)
    uns = pd.read_parquet(run_u.file("generations.parquet"))

    cfg = load_config("configs/tiny_test.yaml", {"output_dir": str(tmp_path / "b"), "name": "s"})
    run_s = RunDir(cfg)
    for k in (0, 1):
        run_generate(cfg, run_s, shard=(k, 2))
        assert not run_s.stage_done("generate")
    merge_generate(cfg, run_s, 2)
    assert run_s.stage_done("generate")
    mer = pd.read_parquet(run_s.file("generations.parquet"))
    assert set(map(tuple, mer[key].values)) == set(map(tuple, uns[key].values))
    assert len(mer) == len(uns)


def _fake_launch(run, ks, n, **meta):
    def fake(stage, config_path, n_, overrides):
        _chunks(run, ks, n=n, config_hash=run.hash, **meta)
    return fake


def test_concurrent_temp_names_do_not_collide(tmp_path, monkeypatch):
    import positional_probe.shard as shard

    seen = []
    real = pd.DataFrame.to_parquet
    monkeypatch.setattr(pd.DataFrame, "to_parquet", lambda self, p, *a, **k: (seen.append(str(p)), real(self, p))[1])
    shard._write_parquet_atomic(pd.DataFrame({"a": [1]}), tmp_path / "items.parquet")
    assert str(os_getpid()) in seen[0]


def os_getpid():
    import os
    return os.getpid()


def test_stale_hash_chunk_is_relaunched_and_refused(run, monkeypatch, tmp_path):
    import positional_probe.shard as shard

    _chunks(run, [0, 1], n=2, config_hash="old")  # written under another config
    with pytest.raises(ShardError, match="different config"):
        merge_chunks(run, "generate", 2)
    calls = []

    class FakePopen:
        def __init__(self, cmd, env=None):
            calls.append(cmd[-1])

        def wait(self):
            return 0

    monkeypatch.setattr(shard.subprocess, "Popen", FakePopen)
    launch_workers("generate", "configs/tiny_test.yaml", 2, {"output_dir": str(tmp_path)})
    assert calls == ["0/2", "1/2"]


def test_run_sharded_merges_then_marks_done(run, monkeypatch):
    import positional_probe.cli as cli
    order = []
    fake = _fake_launch(run, [0, 1], 2)
    monkeypatch.setattr(cli, "launch_workers", lambda *a: (order.append("launch"), fake(*a))[1])
    monkeypatch.setitem(cli.PREPARE, "generate", lambda cfg, r: order.append("prepare"))
    monkeypatch.setitem(cli.SHARDABLE, "generate", (None, lambda cfg, r, n: (
        order.append("merge"), merge_chunks(r, "generate", n), r.mark_done("generate"))))
    cli.run_sharded("generate", run.cfg, run, 2, "configs/tiny_test.yaml", {})
    assert order == ["prepare", "launch", "merge"] and run.stage_done("generate")


def test_run_sharded_failed_launch_leaves_stage_not_done(run, monkeypatch):
    import positional_probe.cli as cli

    def boom(*a):
        raise ShardError("worker(s) [1] failed")

    monkeypatch.setattr(cli, "launch_workers", boom)
    monkeypatch.setitem(cli.PREPARE, "generate", lambda cfg, r: None)
    with pytest.raises(ShardError):
        cli.run_sharded("generate", run.cfg, run, 2, "configs/tiny_test.yaml", {})
    assert not run.stage_done("generate")
    assert not (run.path / "generations.parquet").exists()


def test_force_clears_chunks(run, monkeypatch):
    import positional_probe.cli as cli

    _chunks(run, [0, 1], n=2, config_hash=run.hash)
    monkeypatch.setitem(cli.PREPARE, "generate", lambda cfg, r: None)
    monkeypatch.setattr(cli, "launch_workers", lambda *a: None)
    monkeypatch.setitem(cli.SHARDABLE, "generate", (None, lambda cfg, r, n: None))
    cli.run_sharded("generate", run.cfg, run, 2, "configs/tiny_test.yaml", {}, force=True)
    assert not list((run.path / "shards" / "generate").glob("*.parquet"))


def test_shard_arg_and_non_shardable_gpus(capsys):
    import argparse

    from positional_probe.cli import _shard_arg, main

    assert _shard_arg("1/4") == (1, 4)
    for bad in ("4/4", "x", "1"):
        with pytest.raises(argparse.ArgumentTypeError):
            _shard_arg(bad)
    assert main(["train", "configs/tiny_test.yaml", "--gpus", "2"]) == 1
    assert "--gpus" in capsys.readouterr().err


@pytest.mark.network
def test_worker_cli_writes_chunk_without_marking_done(tmp_path):
    from positional_probe.cli import main
    from positional_probe.shard import _chunk_done, write_resolved_config

    cfg = load_config("configs/tiny_test.yaml", {"output_dir": str(tmp_path)})
    run = RunDir(cfg)
    resolved = write_resolved_config(cfg, run, "generate")
    assert main(["_worker", "generate", str(resolved), "--shard", "0/2"]) == 0
    p = chunk_path(run, "generate", 0, 2)
    assert p.exists() and p.with_suffix(".json").exists() and _chunk_done(run, "generate", 0, 2)
    assert not run.stage_done("generate")
    assert not (run.path / "items.parquet").exists()  # workers leave items.parquet to the launcher


def _extract_inputs(run, text="a"):
    pd.DataFrame({"item_id": ["i0"], "label_x": ["Fox"]}).to_parquet(run.file("items.parquet"))
    pd.DataFrame({"item_id": ["i0"], "text": [text]}).to_parquet(run.file("generations.parquet"))


def test_extract_chunk_stale_after_generations_change(run):
    from positional_probe.shard import _chunk_done

    _extract_inputs(run)
    for k in (0, 1):
        write_chunk(run, "extract", k, 2, pd.DataFrame({"item_id": [f"i{k}"]}), {**META, "config_hash": run.hash})
    assert _chunk_done(run, "extract", 0, 2)
    _extract_inputs(run, text="regenerated")  # generate --force rewrote generations under the same config
    assert not _chunk_done(run, "extract", 0, 2)
    with pytest.raises(ShardError, match="generations"):
        merge_chunks(run, "extract", 2)


def test_rerun_clears_chunks_of_later_shardable_stages(run, monkeypatch):
    import positional_probe.cli as cli

    for stage in ("extract", "steer-select", "steer-report"):
        write_chunk(run, stage, 0, 2, pd.DataFrame({"item_id": ["i0"]}), {**META, "config_hash": run.hash})
    monkeypatch.setitem(cli.STAGES, "generate", lambda cfg, r: None)
    cli.run_stage("generate", run.cfg, run, force=True)
    for stage in ("extract", "steer-select", "steer-report"):
        assert not chunk_path(run, stage, 0, 2).exists(), stage


def test_launch_maps_shards_onto_visible_devices(run, monkeypatch, tmp_path):
    import positional_probe.shard as shard

    envs = []

    class FakePopen:
        def __init__(self, cmd, env=None):
            envs.append(env["CUDA_VISIBLE_DEVICES"])

        def wait(self):
            return 0

    monkeypatch.setattr(shard.subprocess, "Popen", FakePopen)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3,5")
    launch_workers("generate", "configs/tiny_test.yaml", 2, {"output_dir": str(tmp_path)})
    assert envs == ["3", "5"]


@pytest.mark.network
def test_force_regenerate_then_sharded_extract_recomputes(tmp_path, monkeypatch):
    import positional_probe.cli as cli
    import positional_probe.shard as shard

    calls = []

    class InProcessPopen:  # runs each worker command in this process, so launch_workers' resume logic is real
        def __init__(self, cmd, env=None):
            calls.append((cmd[4], cmd[-1]))
            self.rc = cli.main(cmd[3:])

        def wait(self):
            return self.rc

    from types import SimpleNamespace  # only the launcher's Popen: git and others keep the real module
    monkeypatch.setattr(shard, "subprocess", SimpleNamespace(Popen=InProcessPopen))
    path, ov = "configs/tiny_test.yaml", {"output_dir": str(tmp_path)}
    cfg = load_config(path, ov)
    run = RunDir(cfg)
    for name in ("generate", "extract"):
        cli.run_stage(name, cfg, run, gpus=2, config_path=path, overrides=ov)
    first = pd.read_parquet(run.file("logits.parquet"))
    assert (first.reasoning_tokens.dropna() > 0).any()

    calls.clear()
    cli.run_stage("generate", cfg, run, force=True, gpus=2, config_path=path, overrides=ov)
    gens = pd.read_parquet(run.file("generations.parquet"))
    gens.assign(text="").to_parquet(run.file("generations.parquet"))  # the new generations differ
    cli.run_stage("extract", cfg, run, gpus=2, config_path=path, overrides=ov)
    assert ("extract", "0/2") in calls and ("extract", "1/2") in calls
    again = pd.read_parquet(run.file("logits.parquet"))
    assert (again.reasoning_tokens.dropna() == 0).all()  # built from the regenerated (empty) texts
