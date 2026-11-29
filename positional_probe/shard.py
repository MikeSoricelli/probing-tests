"""Per-GPU sharding: deterministic item split, atomic chunks with metadata, checked merge, launcher."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import yaml

from .config import Config, config_to_dict, load_config
from .runs import RunDir

META_KEYS = ("model", "quant", "dtype", "engine", "config_hash", "gpu")


class ShardError(RuntimeError):
    """A shard is missing, failed, or was produced under different settings."""


def _write_parquet_atomic(df: pd.DataFrame, path: Path) -> None:
    """Write via a temp file and rename, so an interrupted write never leaves a chunk that resume trusts."""
    tmp = path.with_name(path.name + ".tmp")
    try:
        df.to_parquet(tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def shard_items(item_ids: list[str], n_tokens: list[int], n: int, k: int) -> list[str]:
    """Shard k of n: items sorted by n_tokens descending (ties by id), dealt round-robin.

    Callers pass one entry per item, so both runs of an item always land in the same shard.
    """
    order = sorted(zip(item_ids, n_tokens), key=lambda t: (-t[1], t[0]))
    return [i for j, (i, _) in enumerate(order) if j % n == k]


def chunk_path(run: RunDir, stage: str, k: int, n: int) -> Path:
    return run.path / "shards" / stage / f"shard_{k:02d}-of-{n:02d}.parquet"


def _sidecar(path: Path) -> Path:
    return path.with_suffix(".json")


def _chunk_done(run: RunDir, stage: str, k: int, n: int) -> bool:
    p = chunk_path(run, stage, k, n)
    return p.exists() and _sidecar(p).exists()  # the sidecar is written last


def write_chunk(run: RunDir, stage: str, k: int, n: int, df: pd.DataFrame, meta: dict) -> None:
    p = chunk_path(run, stage, k, n)
    p.parent.mkdir(parents=True, exist_ok=True)
    _write_parquet_atomic(df, p)
    side = _sidecar(p)
    tmp = side.with_name(side.name + ".tmp")
    tmp.write_text(json.dumps({key: meta.get(key) for key in META_KEYS}, indent=2))
    os.replace(tmp, side)


def read_chunk_meta(run: RunDir, stage: str, k: int, n: int) -> dict:
    return json.loads(_sidecar(chunk_path(run, stage, k, n)).read_text())


def merge_chunks(run: RunDir, stage: str, n: int) -> pd.DataFrame:
    """Concatenate all n chunks; refuse if one is missing or settings (all but gpu) differ."""
    missing = [k for k in range(n) if not _chunk_done(run, stage, k, n)]
    if missing:
        raise ShardError(f"{stage}: missing shard(s) {missing} of {n} in {run.path / 'shards' / stage}; "
                         "re-run to compute only the missing shards")
    metas = [read_chunk_meta(run, stage, k, n) for k in range(n)]
    differ = [key for key in META_KEYS if key != "gpu" and len({json.dumps(m.get(key)) for m in metas}) > 1]
    if differ:
        raise ShardError(f"{stage}: shards disagree on {differ}: "
                         + "; ".join(f"{key}={[m.get(key) for m in metas]}" for key in differ))
    df = pd.concat([pd.read_parquet(chunk_path(run, stage, k, n)) for k in range(n)], ignore_index=True)
    meta_path = run.path / "metadata.json"
    record = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    record.setdefault("shards", {})[stage] = [m.get("gpu") for m in metas]
    meta_path.write_text(json.dumps(record, indent=2))
    return df


def _yaml_dict(cfg: Config) -> dict:
    d = config_to_dict(cfg)
    d["yield"] = d.pop("yield_")  # the YAML key; the dataclass field is a keyword-safe name
    return json.loads(json.dumps(d))  # tuples -> lists so safe_dump accepts them


def write_resolved_config(cfg: Config, run: RunDir, stage: str) -> Path:
    path = run.file(f"shards/{stage}/config.yaml")
    path.write_text(yaml.safe_dump(_yaml_dict(cfg), sort_keys=False))
    return path


def launch_workers(stage: str, config_path: Path, n: int, overrides: dict) -> None:
    """Run one worker per GPU (CUDA_VISIBLE_DEVICES=k), skipping shards whose chunk exists."""
    cfg = load_config(config_path, overrides)
    run = RunDir(cfg)
    resolved = write_resolved_config(cfg, run, stage)
    procs: dict[int, subprocess.Popen] = {}
    for k in range(n):
        if _chunk_done(run, stage, k, n):
            print(f"skip {stage} shard {k}/{n}: chunk exists")
            continue
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(k)}
        cmd = [sys.executable, "-m", "positional_probe", "_worker", stage, str(resolved), "--shard", f"{k}/{n}"]
        procs[k] = subprocess.Popen(cmd, env=env)
    failed = [k for k, p in procs.items() if p.wait() != 0]
    if failed:
        raise ShardError(f"{stage}: worker(s) {failed} of {n} failed; re-run to redo only those shards")
