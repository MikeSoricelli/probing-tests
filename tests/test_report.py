import json
import subprocess
import sys

import pandas as pd

from positional_probe.report import build_report, md_table

HEADINGS = ["## 1. Data and drops", "## 2. Labels and yield", "## 3. Sampled check", "## 4. Probe sweep",
            "## 5. Gate", "## 6. Diagnostics", "## 7. Generalization", "## 8. Steering"]
FIGURES = ["auroc_sweep", "learning_curve", "alpha_curves"]


def test_report_sections_present(synthetic_run_dir):
    out = build_report(synthetic_run_dir)
    text = out.read_text()
    assert out == synthetic_run_dir / "report.md"
    positions = [text.index(h) for h in HEADINGS]
    assert positions == sorted(positions)
    assert "post-final-norm" in text
    assert "not available" not in text
    assert "EXPLORATORY" not in text and "WARNING" not in text and "debug run" not in text
    for f in FIGURES:
        assert (synthetic_run_dir / "figures" / f"{f}.png").stat().st_size > 0
    assert not (synthetic_run_dir / "figures" / "p_hist.png").exists()
    assert "median C" not in text and "C the primary cell chose" in text


def test_report_exploratory_banner_on_gate_fail(report_run):
    text = build_report(report_run(gate_passed=False)).read_text()
    assert "EXPLORATORY" in text.split("## 8. Steering")[1]
    assert "EXPLORATORY" not in text.split("## 8. Steering")[0]


def test_report_budget_warning(report_run):
    text = build_report(report_run(low_mass=("judgebench", 5))).read_text()
    line = text.split("WARNING")[1].splitlines()[0]
    assert "judgebench" in line and "label_mass" in line and "rb-chat" not in line
    assert "WARNING" in text.split("## 2.")[0]


def test_report_without_steering(synthetic_run_dir):
    for f in ("steering/selected.json", "steering/results.parquet", "evaluate/table.parquet",
              "evaluate/verdicts.json"):
        (synthetic_run_dir / f).unlink()
    text = build_report(synthetic_run_dir).read_text()
    assert "## 8. Steering" in text and "not available" in text.split("## 8. Steering")[1]
    assert "## 3. Sampled check" in text
    assert not (synthetic_run_dir / "figures" / "alpha_curves.png").exists()
    assert (synthetic_run_dir / "figures" / "auroc_sweep.png").exists()


def test_report_partial_run(partial_run_dir):
    text = build_report(partial_run_dir).read_text()
    for h in HEADINGS:
        assert h in text
    assert text.count("not available") >= 5
    assert not (partial_run_dir / "figures" / "auroc_sweep.png").exists()


def test_report_infeasible_verdict_shape(synthetic_run_dir):
    section = build_report(synthetic_run_dir).read_text().split("## 8. Steering")[1]
    row = next(ln for ln in section.splitlines() if ln.startswith("| detection\\|0\\|fixed"))
    assert "infeasible" in row
    assert "slot\\|0\\|fixed" in section


def test_report_vllm_note(report_run):
    text = build_report(report_run(engine="vllm")).read_text()
    assert "vLLM readouts" in text and "HF baseline" in text
    assert "0.970" in text  # vllm_hf_agreement
    assert "HF baseline" not in build_report(report_run(engine="hf")).read_text()


def test_report_debug_banner(report_run):
    first = build_report(report_run(model="meta-llama/Llama-3.2-3B-Instruct")).read_text().splitlines()[:3]
    assert any("debug run" in ln and "not a finding" in ln for ln in first)
    assert "debug run" not in build_report(report_run(model="meta-llama/Llama-3.1-8B-Instruct")).read_text()


def test_report_notes_sidedness_and_cosines(synthetic_run_dir):
    section = build_report(synthetic_run_dir).read_text().split("## 8. Steering")[1]
    assert "primacy" in section and "including report_pool" in section
    assert "all_runs\\|slot" in section and "fallback" in section.lower()


def test_report_does_not_import_torch():
    code = ("import sys; import positional_probe.report; "
            "bad = [m for m in ('torch', 'transformers') if m in sys.modules]; "
            "sys.exit(1 if bad else 0)")
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0


def test_md_table_formats_missing_and_bools():
    out = md_table(pd.DataFrame({"a": [1.0, None], "b": [True, False]}))
    assert "| 1.000 | yes |" in out and "| - | no |" in out
    assert "a\\|b" in md_table(pd.DataFrame({"a|b": [1]}))


def test_report_tolerates_null_diagnostics(synthetic_run_dir):
    path = synthetic_run_dir / "probes" / "diagnostics.json"
    doc = json.loads(path.read_text())
    doc["matched"]["auroc"] = None
    path.write_text(json.dumps(doc))
    assert "## 6. Diagnostics" in build_report(synthetic_run_dir).read_text()


def test_report_all_infeasible_failed_gate(report_run):
    run = report_run(gate_passed=False)
    sel_path = run / "steering" / "selected.json"
    sel = json.loads(sel_path.read_text())
    sel["settings"] = {k: None for k in sel["settings"]}
    sel["best_random"] = None
    sel_path.write_text(json.dumps(sel))
    section = build_report(run).read_text().split("## 8. Steering")[1]
    assert "EXPLORATORY" in section
    assert sum("infeasible" in ln for ln in section.splitlines() if ln.startswith("| slot")) >= 1


def test_report_debug_banner_exact_size_and_single_vllm_note(report_run):
    assert "debug run" not in build_report(report_run(model="org/Model-13B")).read_text()
    assert "debug run" not in build_report(report_run(model="org/Model-33B")).read_text()
    assert build_report(report_run(engine="vllm")).read_text().count("HF baseline") == 1


def test_report_sampled_check_without_samples(synthetic_run_dir):
    path = synthetic_run_dir / "evaluate" / "verdicts.json"
    doc = json.loads(path.read_text())
    doc["sampled_check"]["rs"] = None
    path.write_text(json.dumps(doc))
    assert "not available" in build_report(synthetic_run_dir).read_text().split("## 3.")[1].split("## 4.")[0]


def test_report_shows_judgebench_deltas_alongside_pool(synthetic_run_dir):
    text = build_report(synthetic_run_dir).read_text()
    steering = text.split("## 8. Steering")[1]
    jb = steering.split("JudgeBench reporting set")[1]
    row = next(l for l in jb.splitlines() if l.startswith("| slot\\|0\\|fixed"))  # md_table escapes the pipes
    assert "0.300 [0.100, 0.500]" in row and "-0.100 [-0.200, 0.000]" in row  # report_test d PC, d positive
