import json
import subprocess
import sys

import pandas as pd

from positional_probe.report import build_report

HEADINGS = ["## 1. Data", "## 2. Targets", "## 3. Layer sweep", "## 4. Gate", "## 5. Diagnostics",
            "## 6. Flags", "## 7. Generalization", "## 8. Steering"]
FIGURES = ["layer_sweep", "p_hist", "abs_c_hist", "p_vs_abs_c", "alpha_curves"]


def test_report_from_synthetic_run(synthetic_run_dir):
    out = build_report(synthetic_run_dir)
    text = out.read_text()
    assert out == synthetic_run_dir / "report.md"
    positions = [text.index(h) for h in HEADINGS]
    assert positions == sorted(positions)
    assert "PF > 0 = recency (opposite of p)" in text
    assert "normalized by the share of inconsistent pairs" in text
    assert "post-final-norm" in text
    assert "not run" not in text
    for f in FIGURES:
        assert (synthetic_run_dir / "figures" / f"{f}.png").stat().st_size > 0


def test_report_label_mass_warning_and_ceiling(synthetic_run_dir):
    text = build_report(synthetic_run_dir).read_text()
    assert "WARNING" in text and "rewardbench" in text.split("WARNING")[1].splitlines()[0]
    assert "judgebench" not in text.split("WARNING")[1].splitlines()[0]
    assert "ceiling" in text.lower()


def test_report_exploratory_banner_only_when_gate_fails(synthetic_run_dir):
    assert "EXPLORATORY" not in build_report(synthetic_run_dir).read_text()
    gate_path = synthetic_run_dir / "probes" / "gate.json"
    gate = json.loads(gate_path.read_text())
    gate["passed"] = False
    gate_path.write_text(json.dumps(gate))
    text = build_report(synthetic_run_dir).read_text()
    assert "EXPLORATORY" in text.split("## 8. Steering")[1]


def test_report_partial_run(partial_run_dir):
    text = build_report(partial_run_dir).read_text()
    for h in HEADINGS:
        assert h in text
    assert text.count("not run") >= 5
    assert (partial_run_dir / "figures" / "p_hist.png").exists()
    assert not (partial_run_dir / "figures" / "layer_sweep.png").exists()


def test_report_runs_with_one_dataset_missing_sweep(synthetic_run_dir):
    (synthetic_run_dir / "probes" / "rewardbench" / "sweep.parquet").unlink()
    assert "## 3. Layer sweep" in build_report(synthetic_run_dir).read_text()


def test_report_does_not_import_torch():
    code = ("import sys; import positional_probe.report; "
            "bad = [m for m in ('torch', 'transformers') if m in sys.modules]; "
            "sys.exit(1 if bad else 0)")
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0


def test_report_steering_shows_margin_columns_and_note(synthetic_run_dir):
    section = build_report(synthetic_run_dir).read_text().split("## 8. Steering")[1]
    header = next(ln for ln in section.splitlines() if ln.startswith("| dataset"))
    for col in ("|c| before", "|c| after", "|d| before", "|d| after"):
        assert col in header
    assert "margin compression" in section


def test_report_reporting_folds_come_from_run_config(synthetic_run_dir):
    section = build_report(synthetic_run_dir).read_text().split("## 8. Steering")[1]
    assert "reporting folds (2-4)" in section            # config.yaml without these keys: defaults 5 / [0, 1]
    (synthetic_run_dir / "config.yaml").write_text(
        "name: synthetic\nprobe:\n  n_splits: 4\nsteer:\n  selection_folds: [0]\n")
    section = build_report(synthetic_run_dir).read_text().split("## 8. Steering")[1]
    assert "reporting folds (1-3)" in section and "(2-4)" not in section
    (synthetic_run_dir / "config.yaml").write_text(
        "name: synthetic\nprobe:\n  n_splits: 5\nsteer:\n  selection_folds: [1, 3]\n")
    assert "reporting folds (0, 2, 4)" in build_report(synthetic_run_dir).read_text()
