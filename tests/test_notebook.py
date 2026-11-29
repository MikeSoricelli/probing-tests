import ast
from pathlib import Path

import nbformat
import pytest

from positional_probe.cli import STAGES, StageOrderError, run_stage
from positional_probe.config import load_config
from positional_probe.runs import RunDir


def _code_trees(nb):
    for c in nb.cells:
        if c.cell_type == "code":
            # magics become `pass` so indented blocks still parse
            lines = [ln.split(ln.lstrip()[0])[0] + "pass" if ln.lstrip().startswith(("!", "%")) else ln
                     for ln in c.source.splitlines()]
            yield ast.parse("\n".join(lines))


def test_notebook_structure():
    nb = nbformat.read("notebooks/02_judge_position_bias.ipynb", as_version=4)
    nbformat.validate(nb)
    nodes = [n for tree in _code_trees(nb) for n in ast.walk(tree)]
    stages = [n.args[0].value for n in nodes
              if isinstance(n, ast.Call) and getattr(n.func, "id", None) == "run_stage" and n.args]
    assert stages == ["generate", "extract", "train", "steer", "evaluate"]
    assert list(STAGES) == stages
    assert any(isinstance(n, ast.Call) and getattr(n.func, "id", None) == "build_report" for n in nodes)
    assert "vllm" not in "".join(c.source for c in nb.cells if c.cell_type == "code").lower()
    assert not [n for n in nodes if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]  # no pipeline logic
    assert all(not c.outputs for c in nb.cells if c.cell_type == "code")


def test_real_configs_load():
    assert load_config("configs/llama32_3b_smoke.yaml").model.quant == "none"  # v2 runs are unquantized
    assert load_config("configs/llama31_8b_v2.yaml").model.quant == "none"
    assert not Path("configs/llama31_8b_judgebench_rewardbench.yaml").exists()  # the v1 config is gone


def test_real_config_values():
    smoke = load_config("configs/llama32_3b_smoke.yaml")
    assert smoke.model.name == "meta-llama/Llama-3.2-3B-Instruct" and smoke.data.limit == 40
    assert smoke.yield_.n_pool < 500 and smoke.prompt.template == "v2"
    full = load_config("configs/llama31_8b_v2.yaml")
    assert full.model.name == "meta-llama/Llama-3.1-8B-Instruct" and full.data.limit is None
    assert full.steer.alphas == [0, 1, 2, 4, 8] and full.quality.min_label_mass == 0.9


def test_tiny_config_has_no_negative_alphas():
    assert all(a >= 0 for a in load_config("configs/tiny_test.yaml").steer.alphas)


def test_run_stage_skips_done_and_enforces_order(monkeypatch, tmp_path):
    calls = []
    for s in STAGES:
        monkeypatch.setitem(STAGES, s, lambda cfg, run, s=s: (calls.append(s), run.mark_done(s)))
    cfg = load_config("configs/tiny_test.yaml", {"output_dir": str(tmp_path)})
    run = RunDir(cfg)
    with pytest.raises(StageOrderError, match="generate"):
        run_stage("extract", cfg, run)
    assert run_stage("generate", cfg, run) is True
    assert run_stage("generate", cfg, run) is False     # already done: skipped
    assert run_stage("extract", cfg, run) is True
    assert calls == ["generate", "extract"]


def test_notebook_installs_dev_extra():
    nb = nbformat.read("notebooks/02_judge_position_bias.ipynb", as_version=4)
    installs = [ln.strip() for c in nb.cells if c.cell_type == "code"
                for ln in c.source.splitlines() if "pip install" in ln]
    assert len(installs) == 2
    assert any('"positional_probe[dev] @ git+https://github.com/MikeSoricelli/probing-tests.git@main"' in ln
               for ln in installs)
    assert any('-e "..[dev]"' in ln for ln in installs)
