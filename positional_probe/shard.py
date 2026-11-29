"""Per-GPU sharding: deterministic item split, atomic chunks with metadata, checked merge, launcher."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd
import yaml

from .config import Config, config_to_dict, load_config
from .runs import RunDir

META_KEYS = ("model", "quant", "dtype", "engine", "config_hash", "upstream", "gpu")
# Run files a stage's chunks are built from beyond the config: rerunning generate (e.g. with --force)
# rewrites them under the same config hash, so chunks built from the old files must not be reused.
CHUNK_UPSTREAM: dict[str, tuple[str, ...]] = {"extract": ("generations.parquet", "items.parquet")}


class ShardError(RuntimeError):
    """A shard is missing, failed, or was produced under different settings."""


def _write_parquet_atomic(df: pd.DataFrame, path: Path) -> None:
    """Write via a temp file and rename, so an interrupted write never leaves a chunk that resume trusts."""
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")  # unique per process: writers never collide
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


def chunk_upstream(run: RunDir, stage: str) -> str | None:
    """sha256 over the stage's CHUNK_UPSTREAM files (a missing file hashes as absent); None if it has none."""
    files = CHUNK_UPSTREAM.get(stage)
    if not files:
        return None
    h = hashlib.sha256()
    for rel in files:
        p = run.path / rel
        h.update(rel.encode() + b"\0" + (p.read_bytes() if p.exists() else b"<absent>") + b"\0")
    return h.hexdigest()[:16]


def chunk_path(run: RunDir, stage: str, k: int, n: int) -> Path:
    return run.path / "shards" / stage / f"shard_{k:02d}-of-{n:02d}.parquet"


def _sidecar(path: Path) -> Path:
    return path.with_suffix(".json")


def _chunk_done(run: RunDir, stage: str, k: int, n: int) -> bool:
    p = chunk_path(run, stage, k, n)
    if not (p.exists() and _sidecar(p).exists()):  # the sidecar is written last
        return False
    meta = read_chunk_meta(run, stage, k, n)  # stale chunks (other config or upstream files) are redone
    return meta.get("config_hash") == run.hash and meta.get("upstream") == chunk_upstream(run, stage)


def write_chunk(run: RunDir, stage: str, k: int, n: int, df: pd.DataFrame, meta: dict) -> None:
    p = chunk_path(run, stage, k, n)
    p.parent.mkdir(parents=True, exist_ok=True)
    _write_parquet_atomic(df, p)
    side = _sidecar(p)
    tmp = side.with_name(f"{side.name}.{os.getpid()}.tmp")
    meta = {**meta, "upstream": chunk_upstream(run, stage)}
    tmp.write_text(json.dumps({key: meta.get(key) for key in META_KEYS}, indent=2))
    os.replace(tmp, side)


def read_chunk_meta(run: RunDir, stage: str, k: int, n: int) -> dict:
    return json.loads(_sidecar(chunk_path(run, stage, k, n)).read_text())


def merge_chunks(run: RunDir, stage: str, n: int) -> pd.DataFrame:
    """Concatenate all n chunks; refuse if one is missing or settings (all but gpu) differ."""
    missing = [k for k in range(n) if not _sidecar(chunk_path(run, stage, k, n)).exists()
               or not chunk_path(run, stage, k, n).exists()]
    if missing:
        raise ShardError(f"{stage}: missing shard(s) {missing} of {n} in {run.path / 'shards' / stage}; "
                         "re-run to compute only the missing shards")
    metas = [read_chunk_meta(run, stage, k, n) for k in range(n)]
    stale = [k for k, m in enumerate(metas) if m.get("config_hash") != run.hash]
    if stale:
        raise ShardError(f"{stage}: shard(s) {stale} of {n} were written under a different config "
                         f"(run hash {run.hash}); re-run with --force to recompute them")
    upstream = chunk_upstream(run, stage)
    stale = [k for k, m in enumerate(metas) if m.get("upstream") != upstream]
    if stale:
        raise ShardError(f"{stage}: shard(s) {stale} of {n} were built from older "
                         f"{' / '.join(CHUNK_UPSTREAM[stage])}; re-run to recompute them")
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


def clear_chunks(run: RunDir, stage: str) -> None:
    """Delete a stage's chunks (used by --force so old shards are not trusted)."""
    shutil.rmtree(run.path / "shards" / stage, ignore_errors=True)


def launch_workers(stage: str, config_path: Path, n: int, overrides: dict) -> None:
    """Run one worker per GPU (one visible device each), skipping shards whose chunk is current."""
    cfg = load_config(config_path, overrides)
    run = RunDir(cfg)
    resolved = write_resolved_config(cfg, run, stage)
    procs: dict[int, subprocess.Popen] = {}
    visible = [d for d in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if d.strip()]
    for k in range(n):
        if _chunk_done(run, stage, k, n):
            print(f"skip {stage} shard {k}/{n}: chunk exists")
            continue
        # Shard k gets the k-th GPU the launcher may use (its own CUDA_VISIBLE_DEVICES, else device k).
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": visible[k] if k < len(visible) else str(k)}
        cmd = [sys.executable, "-m", "positional_probe", "_worker", stage, str(resolved), "--shard", f"{k}/{n}"]
        procs[k] = subprocess.Popen(cmd, env=env)
    failed = [k for k, p in procs.items() if p.wait() != 0]
    if failed:
        raise ShardError(f"{stage}: worker(s) {failed} of {n} failed; re-run to redo only those shards")
