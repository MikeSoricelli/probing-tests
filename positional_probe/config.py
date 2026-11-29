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
YIELD_SAMPLE, STEER_SETS, LEARNING_CURVE, MATCH, SAMPLED = 8, 9, 10, 11, 12


@dataclass(frozen=True)
class ModelCfg:
    name: str
    quant: str = "auto"
    dtype: str = "bfloat16"
    batch_size: int = 1
    max_prompt_tokens: int = 6144
    chat_template_fallback: bool = False


@dataclass(frozen=True)
class DataCfg:
    datasets: list[str] = field(default_factory=lambda: ["judgebench", "rewardbench"])  # legacy v1, removed later
    pool: list[str] = field(default_factory=lambda: ["rb-chat", "rb-chat-hard", "rb-reasoning", "mt-bench"])
    test: list[str] = field(default_factory=lambda: ["judgebench"])
    reserve: list[str] = field(default_factory=list)
    limit: int | None = None
    sample: str | None = None  # None or "yield"


@dataclass(frozen=True)
class PromptCfg:
    template: str = "v1"  # becomes "v2" once the v2 template exists
    # Empty list means "use the default candidates" (resolved in the prompt module).
    label_candidates: list[str] = field(default_factory=list)
    min_label_mass: float = 0.5


@dataclass(frozen=True)
class GenerateCfg:
    engine: str = "hf"
    max_new_tokens: int = 512
    num_gpus: int = 1
    batch_size: int = 8


@dataclass(frozen=True)
class QualityCfg:
    min_label_mass: float = 0.9
    drop_budget: float = 0.05
    eps: float = 0.5
    eps_grid: list[float] = field(default_factory=lambda: [0, 0.25, 0.5, 1])


@dataclass(frozen=True)
class ProbeCfg:
    primary_layer: int | None = None
    layers: list[int] | None = None  # restrict extraction, the sweep and steering to these; None = all
    positions: list[str] = field(default_factory=lambda: ["pre", "readout"])
    primary_position: str = "pre"
    n_splits: int = 5
    ridge_alphas: list[float] = field(default_factory=lambda: [float(a) for a in np.logspace(-2, 6, 9)])  # legacy
    C_grid: list[float] = field(default_factory=lambda: [float(c) for c in np.logspace(-4, 2, 7)])
    n_boot: int = 2000
    pca_k: list[int] = field(default_factory=lambda: [64, 128, 256])
    curve_fracs: list[float] = field(default_factory=lambda: [0.25, 0.5, 0.75, 1.0])


@dataclass(frozen=True)
class SteerCfg:
    layer_offsets: list[int] = field(default_factory=lambda: [-4, 0, 4])
    alphas: list[float] = field(default_factory=lambda: [0, 1, 2, 4, 8])
    n_random: int = 2
    selection_folds: list[int] = field(default_factory=lambda: [0, 1])
    reporting_folds: list[int] = field(default_factory=lambda: [2, 3, 4])
    selection_n: int = 150
    reporting_pool_n: int = 300
    slot_min: int = 30
    one_sided: float = 0.8


@dataclass(frozen=True)
class EvalCfg:
    rs_samples: int = 3
    rs_temperature: float = 1.0
    noninferiority_pp: float = 2.0
    label_mass_ratio: float = 0.9
    sampled_n: int = 200
    sampled_k: int = 3
    sampled_temperature: float = 1.0
    min_reasoning_ratio: float = 0.5
    max_hit_limit_pp: float = 10.0


@dataclass(frozen=True)
class YieldCfg:
    n_pool: int = 500
    n_test: int = 100
    min_positives: int = 150
    reserve_positives: int = 300


@dataclass(frozen=True)
class Config:
    name: str
    model: ModelCfg
    seed: int = 0
    output_dir: str = "runs"
    data: DataCfg = field(default_factory=DataCfg)
    prompt: PromptCfg = field(default_factory=PromptCfg)
    generate: GenerateCfg = field(default_factory=GenerateCfg)
    quality: QualityCfg = field(default_factory=QualityCfg)
    probe: ProbeCfg = field(default_factory=ProbeCfg)
    steer: SteerCfg = field(default_factory=SteerCfg)
    eval: EvalCfg = field(default_factory=EvalCfg)
    yield_: YieldCfg = field(default_factory=YieldCfg)


# Maps the YAML/override section key to (Config attribute, class); `yield` is a Python keyword.
_SECTIONS = {"model": ModelCfg, "data": DataCfg, "prompt": PromptCfg, "generate": GenerateCfg,
             "quality": QualityCfg, "probe": ProbeCfg, "steer": SteerCfg, "eval": EvalCfg,
             "yield": YieldCfg}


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
    sections = {("yield_" if k == "yield" else k): _SECTIONS[k](**(raw.pop(k, None) or {})) for k in _SECTIONS}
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
