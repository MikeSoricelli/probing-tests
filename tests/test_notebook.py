import ast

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
    assert stages == ["extract", "train", "steer", "evaluate"]
    assert not [n for n in nodes if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]  # no pipeline logic
    assert all(not c.outputs for c in nb.cells if c.cell_type == "code")


def test_real_configs_load():
    assert load_config("configs/llama32_3b_smoke.yaml").model.quant == "auto"
    # The v1 run was done unquantized.
    assert load_config("configs/llama31_8b_judgebench_rewardbench.yaml").model.quant == "none"


def test_real_config_values():
    smoke = load_config("configs/llama32_3b_smoke.yaml")
    assert smoke.model.name == "meta-llama/Llama-3.2-3B-Instruct" and smoke.data.limit == 40
    full = load_config("configs/llama31_8b_judgebench_rewardbench.yaml")
    assert full.model.name == "meta-llama/Llama-3.1-8B-Instruct" and full.data.limit is None
    assert full.steer.alphas == [-8, -4, -2, -1, 0, 1, 2, 4, 8]


def test_run_stage_skips_done_and_enforces_order(monkeypatch, tmp_path):
    calls = []
    for s in STAGES:
        monkeypatch.setitem(STAGES, s, lambda cfg, run, s=s: (calls.append(s), run.mark_done(s)))
    cfg = load_config("configs/tiny_test.yaml", {"output_dir": str(tmp_path)})
    run = RunDir(cfg)
    with pytest.raises(StageOrderError, match="extract"):
        run_stage("train", cfg, run)
    assert run_stage("extract", cfg, run) is True
    assert run_stage("extract", cfg, run) is False      # already done: skipped
    assert run_stage("train", cfg, run) is True
    assert calls == ["extract", "train"]


def test_notebook_installs_quant_extra():
    nb = nbformat.read("notebooks/02_judge_position_bias.ipynb", as_version=4)
    installs = [ln.strip() for c in nb.cells if c.cell_type == "code"
                for ln in c.source.splitlines() if "pip install" in ln]
    assert len(installs) == 2
    assert any('"positional_probe[quant] @ git+https://github.com/MikeSoricelli/probing-tests.git@main"' in ln
               for ln in installs)
    assert any('-e "..[quant]"' in ln for ln in installs)
