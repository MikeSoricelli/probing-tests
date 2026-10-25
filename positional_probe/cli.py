"""Command line: resumable stages over one run folder (spec 10.1)."""
from __future__ import annotations

import argparse
import sys
from collections.abc import Callable
from pathlib import Path

from .config import Config, load_config
from .evaluate import run_evaluate
from .extract import run_extract
from .probe import run_train
from .report import build_report
from .runs import RunDir, StaleRunError
from .sweep import run_steer

# The single stage registry; the notebook runs stages through it too.
STAGES: dict[str, Callable[[Config, RunDir], None]] = {
    "extract": run_extract,
    "train": run_train,
    "steer": run_steer,
    "evaluate": run_evaluate,
}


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

    cfg = load_config(args.config, _overrides(args))
    run = RunDir(cfg, force=args.force)
    stages = list(STAGES) if args.command == "run" else [args.command]
    try:
        for stage in stages:
            if not args.force and run.stage_done(stage):
                print(f"skip {stage}: already done")
                continue
            print(f"{stage}: running")
            STAGES[stage](cfg, run)
    except StaleRunError as e:
        print(f"error: {e}\nPass --force to recompute this run with the current config.", file=sys.stderr)
        return 1
    if args.command == "run":
        print(f"report: {build_report(run.path)}")
    return 0
