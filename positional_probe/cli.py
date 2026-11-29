"""Command line: resumable stages over one run folder (spec 10.1)."""
from __future__ import annotations

import argparse
import sys
from collections.abc import Callable
from pathlib import Path

import pandas as pd

from .config import Config, LayerSelectionError, check_layers, load_config
from .data import load_items
from .extract import merge_extract, run_extract
from .generate import merge_generate, prepare_generate, run_generate
from .evaluate import run_evaluate
from .generate_vllm import STAGE as VLLM_STAGE, check_vllm_quant, merge_generate_vllm, run_generate_vllm
from .probe import run_train
from .report import build_report
from .runs import PrecisionMismatchError, RunDir, StaleRunError
from .shard import ShardError, clear_chunks, launch_workers
from .targets import DropBudgetError
from .sweep import (REPORT_STAGE, SELECT_STAGE, clear_steer, merge_steer_report, merge_steer_select,
                    prepare_steer_round, run_steer, run_steer_report, run_steer_select)
from .yield_check import yield_summary, write_yield


# The single stage registry; the notebook runs stages through it too.
STAGES: dict[str, Callable[[Config, RunDir], None]] = {
    "generate": run_generate,
    "extract": run_extract,
    "train": run_train,
    "steer": run_steer,
    "evaluate": run_evaluate,
}


# GPU stages that can run sharded: stage -> (run_fn(cfg, run, shard=(k, n)), merge_fn(cfg, run, n)).
# A later task registers evaluate here.
SHARDABLE: dict[str, tuple[Callable, Callable]] = {
    "generate": (run_generate, merge_generate),
    "extract": (run_extract, merge_extract),
    # vLLM generation: its own worker/chunk name so `_worker` can dispatch it; merge marks "generate" done.
    VLLM_STAGE: (run_generate_vllm, merge_generate_vllm),
    # Steering's two worker rounds (see ROUNDS): the select merge runs the selection in the launcher.
    SELECT_STAGE: (run_steer_select, merge_steer_select),
    REPORT_STAGE: (run_steer_report, merge_steer_report),
}
# Stages that run sharded as several worker rounds, each followed by its merge in the launcher.
ROUNDS: dict[str, list[str]] = {"steer": [SELECT_STAGE, REPORT_STAGE]}
# Outputs a forced stage must not reuse (beyond its shard chunks).
FORCE_CLEAR: dict[str, Callable[[RunDir], None]] = {"steer": clear_steer}
# Optional launcher-side step run once before workers start (e.g. writing shared inputs).
PREPARE: dict[str, Callable[[Config, RunDir], None]] = {"generate": prepare_generate,
                                                        VLLM_STAGE: prepare_generate,
                                                        SELECT_STAGE: prepare_steer_round(SELECT_STAGE),
                                                        REPORT_STAGE: prepare_steer_round(REPORT_STAGE)}


def invalidate_after(run: RunDir, name: str) -> None:
    """A stage reran: drop the done-markers and shard chunks of every later stage (built on its old outputs)."""
    later = list(STAGES)[list(STAGES).index(name) + 1:]
    run.clear_done(later)
    for stage in later:
        for chunked in ROUNDS.get(stage, [stage]):
            if chunked in SHARDABLE:
                clear_chunks(run, chunked)


class StageOrderError(RuntimeError):
    """A stage was requested while an earlier stage is not done for this config."""


def run_stage(name: str, cfg: Config, run: RunDir, force: bool = False, gpus: int = 1,
              config_path: Path | None = None, overrides: dict | None = None) -> bool:
    """Run one stage unless it is already done; refuse if an upstream stage is not current.

    Returns True if the stage ran, False if it was skipped. Shared by the CLI and the notebook.
    """
    if not force and run.stage_done(name):
        print(f"skip {name}: already done")
        return False
    order = list(STAGES)
    # A stage reads its upstream outputs, so they must be current for this config.
    missing = next((s for s in order[:order.index(name)] if not run.stage_done(s)), None)
    if missing:
        raise StageOrderError(
            f"cannot run {name}: earlier stage '{missing}' is not done for this config "
            f"(hash {run.hash}) in {run.path}. Run '{missing}' first, or use the 'run' command.")
    print(f"{name}: running")
    if force and name in FORCE_CLEAR:
        FORCE_CLEAR[name](run)
    if name == "generate" and cfg.generate.engine == "vllm":
        generate_vllm(cfg, run, gpus, config_path, overrides or {}, force=force)
    elif gpus > 1 and (name in SHARDABLE or name in ROUNDS):
        run_sharded(name, cfg, run, gpus, config_path, overrides or {}, force=force)
    else:  # train and evaluate always run in-process (CPU / one GPU)
        STAGES[name](cfg, run)
    invalidate_after(run, name)  # later stages were built on the old outputs
    return True


def run_sharded(name: str, cfg: Config, run: RunDir, gpus: int, config_path: Path | None,
                overrides: dict, force: bool = False) -> None:
    """Workers (one per GPU) write chunks; then the stage's merge writes outputs and marks it done."""
    if name not in SHARDABLE and name not in ROUNDS:
        raise ValueError(f"stage '{name}' does not support --gpus > 1")
    if config_path is None:
        raise ValueError("sharded runs need the config path so workers can load the resolved config")
    for stage in ROUNDS.get(name, [name]):
        if force:
            clear_chunks(run, stage)
        if stage in PREPARE:
            PREPARE[stage](cfg, run)
        launch_workers(stage, config_path, gpus, overrides)
        SHARDABLE[stage][1](cfg, run, gpus)


def generate_vllm(cfg: Config, run: RunDir, gpus: int, config_path: Path, overrides: dict,
                  force: bool = False) -> bool:
    """vLLM generation over `gpus` GPUs, one engine per worker subprocess (also with 1 GPU, so the engine's
    GPU memory is freed before HF stages load the model in this process).

    Returns False if the generate stage was already done. Marks `generate` done via the merge.
    """
    if not force and run.stage_done("generate"):
        print("skip generate: already done")
        return False
    check_vllm_quant(cfg)
    print(f"generate (vllm, {gpus} gpu{'s' if gpus != 1 else ''}): running")
    run_sharded(VLLM_STAGE, cfg, run, gpus, config_path, overrides, force=force)
    invalidate_after(run, "generate")  # downstream stages were built on the old generations
    return True


def yield_check(cfg: Config, config_path: Path, overrides: dict, gpus: int, force: bool = False) -> int:
    """Phase-1 checkpoint: generate + extract a yield sample, then summarise. Exit code 2 on any stop reason.

    `cfg` is the user's config (overrides applied); the yield run is `<name>-yield` with data.sample=yield.
    """
    overrides = {**overrides, "name": f"{cfg.name}-yield", "data.sample": "yield"}
    ycfg = load_config(config_path, overrides)
    run = RunDir(ycfg, force=force)
    if not run.stage_done("generate") or force:
        if ycfg.generate.engine == "vllm":
            generate_vllm(ycfg, run, gpus, config_path, overrides, force)
        elif gpus > 1:
            run_sharded("generate", ycfg, run, gpus, config_path, overrides, force=force)
        else:
            run_generate(ycfg, run)
        invalidate_after(run, "generate")
    else:
        print("skip generate: already done")
    if not run.stage_done("extract") or force:
        if gpus > 1:
            run_sharded("extract", ycfg, run, gpus, config_path, overrides, force=force)
        else:
            run_extract(ycfg, run)
    else:
        print("skip extract: already done")
    # Pool sizes come from the full (unsampled) item table.
    full = load_items(load_config(config_path, {**overrides, "data.sample": None}))
    pool = full[full["role"] == "pool"]
    pool_sizes = {str(k): int(v) for k, v in pool.groupby("dataset").size().items()}
    summary = yield_summary(pd.read_parquet(run.file("targets.parquet")), pd.read_parquet(run.file("logits.parquet")),
                            pd.read_parquet(run.file("items.parquet")), pool_sizes, ycfg.yield_, ycfg.quality,
                            slot_min=ycfg.steer.slot_min)
    print(f"yield summary: {write_yield(run.path, summary)}")
    for reason in summary["stop_reasons"]:
        print(f"STOP: {reason}")
    return 2 if summary["stop_reasons"] else 0


def _shard_arg(text: str) -> tuple[int, int]:
    try:
        k, n = (int(x) for x in text.split("/"))
        assert 0 <= k < n
    except (ValueError, AssertionError):
        raise argparse.ArgumentTypeError(f"--shard expects k/n with 0 <= k < n, got {text!r}") from None
    return k, n


def _layers(text: str) -> list[int]:
    try:
        return [int(x) for x in text.split(",") if x.strip()]
    except ValueError:
        raise argparse.ArgumentTypeError(f"--layers expects comma-separated integers, got {text!r}") from None


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m positional_probe")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("run", *STAGES, "generate-vllm", "yield-check"):
        p = sub.add_parser(name)
        p.add_argument("config", type=Path)
        p.add_argument("--force", action="store_true", help="recompute stages that are already done")
        p.add_argument("--model", help="override model.name")
        p.add_argument("--limit", type=int, help="override data.limit (items per dataset)")
        p.add_argument("--quant", help="override model.quant")
        p.add_argument("--layers", type=_layers, help="comma-separated layers to extract, probe and steer")
        p.add_argument("--output-dir", help="override output_dir (parent of the run folder)")
        p.add_argument("--engine", choices=("hf", "vllm"), help="override generate.engine")
        p.add_argument("--gpus", type=int, default=1, help="shard GPU stages over this many GPUs")
        if name == "run":
            p.add_argument("--stop-after", choices=list(STAGES), help="run stages up to and including this one")
    w = sub.add_parser("_worker")  # internal: one shard of a stage, launched by --gpus
    w.add_argument("stage", choices=sorted(SHARDABLE))
    w.add_argument("config", type=Path)
    w.add_argument("--shard", type=_shard_arg, required=True)
    p = sub.add_parser("report", help="rebuild report.md and figures from a run folder (CPU only)")
    p.add_argument("run_dir", type=Path)
    return parser


def _overrides(args: argparse.Namespace) -> dict:
    flags = {"model.name": args.model, "data.limit": args.limit, "model.quant": args.quant,
             "probe.layers": args.layers, "output_dir": args.output_dir, "generate.engine": args.engine}
    return {k: v for k, v in flags.items() if v is not None}


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.command == "report":
        print(f"report: {build_report(args.run_dir)}")
        return 0

    if args.command == "_worker":
        cfg = load_config(args.config)  # the launcher's resolved config, overrides already applied
        SHARDABLE[args.stage][0](cfg, RunDir(cfg), shard=args.shard)
        return 0

    if args.gpus > 1 and args.command not in (*SHARDABLE, *ROUNDS, "run", "yield-check"):
        print(f"error: stage '{args.command}' does not support --gpus > 1", file=sys.stderr)
        return 1
    overrides = _overrides(args)
    cfg = load_config(args.config, overrides)
    if cfg.probe.layers is not None:
        # Validate before any stage (and any GPU work); the model's depth is checked again in extract.
        try:
            layers = check_layers(cfg.probe.layers, cfg.probe.primary_layer)
        except LayerSelectionError as e:
            print(f"error: {e}", file=sys.stderr)
            return 1
        overrides = {**overrides, "probe.layers": layers}  # canonical form for the hash
        cfg = load_config(args.config, overrides)
    if args.command == VLLM_STAGE and cfg.generate.engine != "vllm":
        print(f"error: generate-vllm needs generate.engine == 'vllm' but the resolved config has "
              f"{cfg.generate.engine!r}; set generate.engine: vllm in the config or pass --engine vllm",
              file=sys.stderr)
        return 1
    if cfg.generate.engine == "vllm":
        try:
            check_vllm_quant(cfg)
        except ValueError as e:
            print(f"error: {e}", file=sys.stderr)
            return 1
    if args.command == "yield-check":
        try:
            return yield_check(cfg, args.config, overrides, args.gpus, args.force)
        except (StaleRunError, ShardError, PrecisionMismatchError, LayerSelectionError, DropBudgetError) as e:
            print(f"error: {e}", file=sys.stderr)
            return 1
    run = RunDir(cfg, force=args.force)
    if args.command == VLLM_STAGE:
        try:
            generate_vllm(cfg, run, args.gpus, args.config, overrides, args.force)
        except (StaleRunError, ShardError) as e:
            print(f"error: {e}", file=sys.stderr)
            return 1
        return 0
    stages = list(STAGES) if args.command == "run" else [args.command]
    if args.command == "run" and args.stop_after:
        stages = stages[:stages.index(args.stop_after) + 1]
    stage = stages[0]
    try:
        for stage in stages:
            run_stage(stage, cfg, run, force=args.force, gpus=args.gpus,
                      config_path=args.config, overrides=overrides)
    except StaleRunError as e:
        print(f"error: {e}", file=sys.stderr)  # the message names --force
        return 1
    except PrecisionMismatchError as e:
        print(f"error in stage '{stage}': {e}\nThe loaded model does not match the one extract recorded "
              f"in {run.path}; re-run extract with --force (it recomputes everything downstream), or use "
              "the recorded model/quant/dtype.", file=sys.stderr)
        return 1
    except (StageOrderError, LayerSelectionError, ShardError, DropBudgetError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    if args.command == "run":
        print(f"report: {build_report(run.path)}")
    return 0
