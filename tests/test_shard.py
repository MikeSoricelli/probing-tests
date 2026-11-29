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
        write_chunk(run, "generate", k, n, pd.DataFrame({"item_id": [f"i{k}"], "run": [1]}), {**META, **meta})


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
