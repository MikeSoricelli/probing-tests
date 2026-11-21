"""Command line: resumable stages over one run folder (spec 10.1)."""
from __future__ import annotations

import argparse
import sys
from collections.abc import Callable
from pathlib import Path

from .config import Config, LayerSelectionError, check_layers, load_config
from .evaluate import run_evaluate
from .extract import run_extract
from .probe import run_train
from .report import build_report
from .runs import PrecisionMismatchError, RunDir, StaleRunError
from .sweep import run_steer

# The single stage registry; the notebook runs stages through it too.
STAGES: dict[str, Callable[[Config, RunDir], None]] = {
    "extract": run_extract,
    "train": run_train,
    "steer": run_steer,
    "evaluate": run_evaluate,
}


class StageOrderError(RuntimeError):
    """A stage was requested while an earlier stage is not done for this config."""


def run_stage(name: str, cfg: Config, run: RunDir, force: bool = False) -> bool:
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
    STAGES[name](cfg, run)
    run.clear_done(order[order.index(name) + 1:])  # later stages were built on the old outputs
    return True


def _layers(text: str) -> list[int]:
    try:
        return [int(x) for x in text.split(",") if x.strip()]
    except ValueError:
        raise argparse.ArgumentTypeError(f"--layers expects comma-separated integers, got {text!r}") from None


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m positional_probe")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("run", *STAGES):
        p = sub.add_parser(name)
        p.add_argument("config", type=Path)
        p.add_argument("--force", action="store_true", help="recompute stages that are already done")
        p.add_argument("--model", help="override model.name")
        p.add_argument("--limit", type=int, help="override data.limit (items per dataset)")
        p.add_argument("--quant", help="override model.quant")
        p.add_argument("--layers", type=_layers, help="comma-separated layers to extract, probe and steer")
        p.add_argument("--output-dir", help="override output_dir (parent of the run folder)")
    p = sub.add_parser("report", help="rebuild report.md and figures from a run folder (CPU only)")
    p.add_argument("run_dir", type=Path)
    return parser


def _overrides(args: argparse.Namespace) -> dict:
    flags = {"model.name": args.model, "data.limit": args.limit, "model.quant": args.quant,
             "probe.layers": args.layers, "output_dir": args.output_dir}
    return {k: v for k, v in flags.items() if v is not None}


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.command == "report":
        print(f"report: {build_report(args.run_dir)}")
        return 0

    overrides = _overrides(args)
    cfg = load_config(args.config, overrides)
    if cfg.probe.layers is not None:
        # Validate before any stage (and any GPU work); the model's depth is checked again in extract.
        try:
            layers = check_layers(cfg.probe.layers, cfg.probe.primary_layer)
        except LayerSelectionError as e:
            print(f"error: {e}", file=sys.stderr)
            return 1
        cfg = load_config(args.config, {**overrides, "probe.layers": layers})  # canonical form for the hash
    run = RunDir(cfg, force=args.force)
    stages = list(STAGES) if args.command == "run" else [args.command]
    stage = stages[0]
    try:
        for stage in stages:
            run_stage(stage, cfg, run, force=args.force)
    except StaleRunError as e:
        print(f"error: {e}", file=sys.stderr)  # the message names --force
        return 1
    except PrecisionMismatchError as e:
        print(f"error in stage '{stage}': {e}\nThe loaded model does not match the one extract recorded "
              f"in {run.path}; re-run extract with --force (it recomputes everything downstream), or use "
              "the recorded model/quant/dtype.", file=sys.stderr)
        return 1
    except (StageOrderError, LayerSelectionError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    if args.command == "run":
        print(f"report: {build_report(run.path)}")
    return 0
