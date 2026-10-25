"""Run configuration: frozen dataclasses loaded from YAML with dotted-key overrides."""
from __future__ import annotations

import dataclasses
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

# Purpose constants: each random purpose uses default_rng([seed, PURPOSE]).
LABELS, XY_ASSIGN, FOLDS, RANDOM_DIRS, SAMPLING, BOOTSTRAP, SHUFFLE = 1, 2, 3, 4, 5, 6, 7


@dataclass(frozen=True)
class ModelCfg:
    name: str
    quant: str = "auto"
    dtype: str = "bfloat16"
    batch_size: int = 1
    max_prompt_tokens: int = 4096
    chat_template_fallback: bool = False


@dataclass(frozen=True)
class DataCfg:
    datasets: list[str] = field(default_factory=lambda: ["judgebench", "rewardbench"])
    limit: int | None = None


@dataclass(frozen=True)
class PromptCfg:
    template: str = "v1"
    # Empty list means "use the default candidates" (resolved in the prompt module).
    label_candidates: list[str] = field(default_factory=list)
    min_label_mass: float = 0.5


@dataclass(frozen=True)
class ProbeCfg:
    primary_layer: int | None = None
    layers: list[int] | None = None  # restrict extraction, the sweep and steering to these; None = all
    n_splits: int = 5
    ridge_alphas: list[float] = field(default_factory=lambda: [float(a) for a in np.logspace(-2, 6, 9)])
    n_boot: int = 2000


@dataclass(frozen=True)
class SteerCfg:
    layer_offsets: list[int] = field(default_factory=lambda: [-4, 0, 4])
    alphas: list[float] = field(default_factory=lambda: [-8, -4, -2, -1, 0, 1, 2, 4, 8])
    n_random: int = 3
    selection_folds: list[int] = field(default_factory=lambda: [0, 1])


@dataclass(frozen=True)
class EvalCfg:
    rs_samples: int = 3
    rs_temperature: float = 1.0
    noninferiority_pp: float = 2.0
    label_mass_ratio: float = 0.9


@dataclass(frozen=True)
class Config:
    name: str
    model: ModelCfg
    seed: int = 0
    output_dir: str = "runs"
    data: DataCfg = field(default_factory=DataCfg)
    prompt: PromptCfg = field(default_factory=PromptCfg)
    probe: ProbeCfg = field(default_factory=ProbeCfg)
    steer: SteerCfg = field(default_factory=SteerCfg)
    eval: EvalCfg = field(default_factory=EvalCfg)


_SECTIONS = {"model": ModelCfg, "data": DataCfg, "prompt": PromptCfg,
             "probe": ProbeCfg, "steer": SteerCfg, "eval": EvalCfg}


def _apply_overrides(raw: dict, overrides: dict) -> dict:
    for key, value in overrides.items():
        node = raw
        *parents, leaf = key.split(".")
        for p in parents:
            node = node.setdefault(p, {})
        node[leaf] = value
    return raw


def load_config(path: str | Path, overrides: dict | None = None) -> Config:
    raw = yaml.safe_load(Path(path).read_text()) or {}
    raw = _apply_overrides(raw, overrides or {})
    sections = {k: _SECTIONS[k](**raw.pop(k, {})) for k in _SECTIONS}
    return Config(**raw, **sections)


def config_to_dict(cfg: Config) -> dict:
    return dataclasses.asdict(cfg)


def config_hash(cfg: Config) -> str:
    canonical = json.dumps(config_to_dict(cfg), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()[:12]


class LayerSelectionError(ValueError):
    """probe.layers cannot serve the run: empty, out of range, or missing the primary layer."""


def check_layers(layers: list[int], primary: int | None, n_layers: int | None = None) -> list[int]:
    """Validated layer selection, deduplicated and sorted.

    `primary` is checked to be among the layers when known (cfg.probe.primary_layer, or n_layers // 2
    once the model is loaded); the upper range bound is checked when n_layers is known.
    """
    out = sorted(set(int(l) for l in layers))
    if not out:
        raise LayerSelectionError("probe.layers is empty; list at least the primary layer, or omit it for all layers")
    upper = n_layers if n_layers is not None else float("inf")
    bad = [l for l in out if not 0 <= l < upper]
    if bad:
        bound = f"[0, {n_layers})" if n_layers is not None else "[0, n_layers)"
        raise LayerSelectionError(f"probe.layers {bad} outside the model's layers {bound}")
    if primary is not None and primary not in out:
        raise LayerSelectionError(
            f"probe.layers {out} does not include the primary layer {primary}, which the gate and steering "
            "need; add it to the layers or set probe.primary_layer to one of them")
    return out


def rng(cfg: Config, purpose: int) -> np.random.Generator:
    return np.random.default_rng([cfg.seed, purpose])
