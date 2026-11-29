"""Run folder: resolved config, metadata, stage markers and precision guard."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import yaml

from . import __version__
from .config import Config, config_hash, config_to_dict


class StaleRunError(RuntimeError):
    """A stage marker was written under a different config than the current one."""


class PrecisionMismatchError(RuntimeError):
    """Model name, quantisation or dtype differs from what the run recorded."""


def _git_commit() -> str | None:
    try:
        # The package's own checkout, not whatever directory the run was started from.
        out = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True,
                             cwd=Path(__file__).parent)
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _gpu_name() -> str | None:
    try:
        import torch

        return torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except Exception:
        return None


class RunDir:
    def __init__(self, cfg: Config, root: Path | None = None, force: bool = False):
        self.cfg = cfg
        self.hash = config_hash(cfg)
        self.path = Path(root if root is not None else cfg.output_dir) / cfg.name
        self.path.mkdir(parents=True, exist_ok=True)
        if force:
            for marker in self._markers():
                if marker.read_text().strip() != self.hash:
                    marker.unlink()

    def _markers(self) -> list[Path]:
        return list((self.path / "stages").glob("*.done"))

    def file(self, rel: str) -> Path:
        p = self.path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    def write_metadata(self, model_meta: dict) -> None:
        self.file("config.yaml").write_text(yaml.safe_dump(config_to_dict(self.cfg), sort_keys=False))
        meta = {
            "model": model_meta.get("model"),
            "quant": model_meta.get("quant"),
            "dtype": model_meta.get("dtype"),
            "gpu": _gpu_name(),
            "package_version": __version__,
            "git_commit": _git_commit(),
            "config_hash": self.hash,
        }
        meta.update({k: model_meta[k] for k in ("n_layers", "d_model") if model_meta.get(k) is not None})
        old = self.path / "metadata.json"
        if old.exists() and "shards" in (prev := json.loads(old.read_text())):
            meta["shards"] = prev["shards"]  # per-shard GPU record from merge_chunks survives a rewrite
        self.file("metadata.json").write_text(json.dumps(meta, indent=2))

    def _marker(self, stage: str) -> Path:
        return self.path / "stages" / f"{stage}.done"

    def stage_done(self, stage: str) -> bool:
        marker = self._marker(stage)
        if not marker.exists():
            return False
        recorded = marker.read_text().strip()
        if recorded != self.hash:
            raise StaleRunError(
                f"stage '{stage}' in {self.path} was completed with config {recorded}, "
                f"current config is {self.hash}; use a new run name or recompute with --force"
            )
        return True

    def mark_done(self, stage: str) -> None:
        self.file(f"stages/{stage}.done").write_text(self.hash)

    def clear_done(self, stages) -> None:
        """Remove the done-markers of these stages (missing markers are ignored)."""
        for stage in stages:
            self._marker(stage).unlink(missing_ok=True)

    def check_precision(self, model_meta: dict) -> None:
        meta_path = self.path / "metadata.json"
        if not meta_path.exists():
            return
        recorded = json.loads(meta_path.read_text())
        diffs = {k: (recorded.get(k), model_meta.get(k)) for k in ("model", "quant", "dtype")
                 if recorded.get(k) != model_meta.get(k)}
        if diffs:
            raise PrecisionMismatchError(f"run recorded vs loaded (model/quant/dtype): {diffs}")
