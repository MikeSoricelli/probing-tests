import subprocess
import sys

import pandas as pd
import pytest

from positional_probe.config import load_config
from positional_probe.generate import GEN_COLUMNS, build_items, prompt_table, sampled_selection
from positional_probe.generate_vllm import STAGE, merge_generate_vllm, vllm_requests
from positional_probe.runs import RunDir
from positional_probe.shard import write_chunk


def _table():
    return pd.DataFrame({"item_id": ["a", "a", "b", "b"], "run": [1, 2, 1, 2], "prompt": list("wxyz"),
                         "n_prompt_tokens": 1, "too_long": False})


def test_vllm_requests_params():
    cfg = load_config("configs/tiny_test.yaml")
    reqs = vllm_requests(_table(), cfg, sampled_ids={"b"}, seed=7)
    assert [p for p, _ in reqs] == list("wxyz") + ["y", "z"]
    for _, kw in reqs[:4]:
        assert kw["temperature"] == 0 and "stop" not in kw and "n" not in kw
        assert kw["max_tokens"] == cfg.generate.max_new_tokens
    for _, kw in reqs[4:]:
        assert kw["n"] == 3 and kw["temperature"] == cfg.eval.sampled_temperature and kw["seed"] in (7, 8)
        assert "stop" not in kw


def test_completion_row_truncates_client_side():
    from types import SimpleNamespace as NS

    from positional_probe.generate_vllm import _completion_row
    t = NS(item_id="a", run=1)
    comp = NS(text="Some reasoning.\n\nFinal verdict: Response Fox", token_ids=[1] * 9, finish_reason="stop")
    row = _completion_row(t, {"a": ("Fox", "Owl")}, comp, "unsteered")
    assert row["text"] == "Some reasoning." and row["stop_reason"] == "final_verdict"
    assert row["written_verdict"] == "Fox" and row["engine"] == "vllm" and row["n_gen_tokens"] == 9
    assert row["hit_limit"] is False
    cut = NS(text="rambling", token_ids=[1] * 4, finish_reason="length")
    row = _completion_row(t, {"a": ("Fox", "Owl")}, cut, "unsteered")
    assert row["hit_limit"] is True and row["stop_reason"] == "limit" and row["written_verdict"] is None
    # spec 5.2: hit_limit means truncated by the token limit, not by "Final verdict"
    late = NS(text="reasoning\nFinal verdict: Response Fox and more", token_ids=[1] * 4, finish_reason="length")
    row = _completion_row(t, {"a": ("Fox", "Owl")}, late, "unsteered")
    assert row["stop_reason"] == "final_verdict" and row["hit_limit"] is False


def test_vllm_import_isolated():
    code = ("import sys, positional_probe.cli, positional_probe.generate_vllm\n"
            "assert 'vllm' not in sys.modules")
    subprocess.run([sys.executable, "-c", code], check=True)


def test_generate_vllm_requires_vllm_engine(capsys):
    from positional_probe.cli import main
    assert main(["generate-vllm", "configs/tiny_test.yaml", "--gpus", "2"]) == 1
    assert "--engine vllm" in capsys.readouterr().err


def test_engine_flag_changes_config_hash(tmp_path):
    from positional_probe.cli import _overrides, _parser
    args = _parser().parse_args(["extract", "configs/tiny_test.yaml", "--engine", "vllm"])
    cfg = load_config("configs/tiny_test.yaml", _overrides(args))
    assert cfg.generate.engine == "vllm"
    assert cfg.generate.engine != load_config("configs/tiny_test.yaml").generate.engine


def test_generate_vllm_cli_launches_and_merges(tmp_path, monkeypatch):
    import positional_probe.cli as cli
    order = []
    cfg = load_config("configs/tiny_test.yaml", {"output_dir": str(tmp_path), "generate.engine": "vllm"})
    run = RunDir(cfg)

    def fake_launch(stage, config_path, n, overrides):
        order.append(("launch", stage, n))
        for k in range(n):
            df = pd.DataFrame([{c: None for c in GEN_COLUMNS}])
            write_chunk(run, stage, k, n, df, {"engine": "vllm", "config_hash": run.hash})

    monkeypatch.setattr(cli, "launch_workers", fake_launch)
    monkeypatch.setitem(cli.PREPARE, STAGE, lambda c, r: order.append("prepare"))
    rc = cli.main(["generate-vllm", "configs/tiny_test.yaml", "--engine", "vllm", "--gpus", "2",
                   "--output-dir", str(tmp_path)])
    assert rc == 0 and order == ["prepare", ("launch", STAGE, 2)]
    assert run.stage_done("generate")
    assert len(pd.read_parquet(run.file("generations.parquet"))) == 2


def test_generate_vllm_single_gpu_runs_in_a_subprocess(tmp_path, monkeypatch):
    """With --gpus 1 the vLLM engine still runs in its own process, so later HF stages get a free GPU."""
    import positional_probe.cli as cli
    import positional_probe.shard as shard
    from types import SimpleNamespace

    cfg = load_config("configs/tiny_test.yaml", {"output_dir": str(tmp_path), "generate.engine": "vllm"})
    run = RunDir(cfg)
    cmds = []

    class FakePopen:
        def __init__(self, cmd, env=None):
            cmds.append(cmd)
            write_chunk(run, STAGE, 0, 1, pd.DataFrame([{c_: None for c_ in GEN_COLUMNS}]),
                        {"engine": "vllm", "config_hash": run.hash})

        def wait(self):
            return 0

    def in_process(*a, **k):
        raise AssertionError("the vLLM worker must not run in the launcher process")

    monkeypatch.setattr(shard, "subprocess", SimpleNamespace(Popen=FakePopen))
    monkeypatch.setitem(cli.PREPARE, STAGE, lambda c, r: None)
    monkeypatch.setitem(cli.SHARDABLE, STAGE, (in_process, merge_generate_vllm))
    assert cli.generate_vllm(cfg, run, 1, "configs/tiny_test.yaml", {"output_dir": str(tmp_path),
                                                                     "generate.engine": "vllm"}) is True
    assert len(cmds) == 1 and cmds[0][3:5] == ["_worker", STAGE] and cmds[0][-2:] == ["--shard", "0/1"]
    assert run.stage_done("generate")


def test_llm_kwargs_cap_context_length():
    from types import SimpleNamespace as NS

    from positional_probe.generate_vllm import CONTEXT_MARGIN, llm_kwargs
    cfg = load_config("configs/tiny_test.yaml", {"model.max_prompt_tokens": 6144, "generate.max_new_tokens": 512})
    kw = llm_kwargs(cfg, NS(max_position_embeddings=131072))
    assert kw == {"model": cfg.model.name, "dtype": cfg.model.dtype, "max_model_len": 6144 + 512 + CONTEXT_MARGIN}
    assert CONTEXT_MARGIN == 64
    assert llm_kwargs(cfg, NS(max_position_embeddings=2048))["max_model_len"] == 2048
    assert llm_kwargs(cfg, NS())["max_model_len"] == 6144 + 512 + 64


def test_vllm_rejects_auto_quant(tmp_path, capsys):
    from positional_probe.cli import main
    from positional_probe.generate_vllm import check_vllm_quant

    for quant in ("auto", "8bit"):
        with pytest.raises(ValueError, match="quant none"):
            check_vllm_quant(load_config("configs/tiny_test.yaml", {"model.quant": quant}))
    check_vllm_quant(load_config("configs/tiny_test.yaml"))  # none is fine
    for cmd in ("generate-vllm", "run", "yield-check"):
        assert main([cmd, "configs/tiny_test.yaml", "--engine", "vllm", "--quant", "auto",
                     "--output-dir", str(tmp_path)]) == 1
        assert "quant none" in capsys.readouterr().err
    assert not (tmp_path / "tiny_test" / "generations.parquet").exists()


@pytest.mark.network
def test_vllm_and_hf_prompts_identical(tmp_path):
    from transformers import AutoTokenizer
    cfg = load_config("configs/tiny_test.yaml")
    tok = AutoTokenizer.from_pretrained(cfg.model.name)
    run = RunDir(cfg, root=tmp_path)
    table = prompt_table(cfg, run, tok)
    items = pd.read_parquet(run.file("items.parquet"))
    hf_prompts = table.prompt.tolist()  # the HF path feeds exactly these strings to generate_hf
    keep = table[~table.too_long]
    chosen, _ = sampled_selection(cfg, items, keep)
    reqs = vllm_requests(keep, cfg, chosen)
    assert [p for p, _ in reqs[:len(keep)]] == keep.prompt.tolist()
    assert all(p.encode() == q.encode() for (p, _), q in zip(reqs, keep.prompt.tolist()))
    assert set(keep.prompt) <= set(hf_prompts)
    assert chosen <= set(items.item_id)


@pytest.mark.gpu
def test_vllm_schema(tmp_path):
    from positional_probe.cli import main
    cfg = load_config("configs/tiny_test.yaml", {"output_dir": str(tmp_path), "generate.engine": "vllm",
                                                  "data.limit": 2})
    assert main(["generate-vllm", "configs/tiny_test.yaml", "--engine", "vllm", "--limit", "2",
                 "--output-dir", str(tmp_path)]) == 0
    gens = pd.read_parquet(RunDir(cfg).file("generations.parquet"))
    assert list(gens.columns) == GEN_COLUMNS and (gens.engine == "vllm").all()


@pytest.mark.network
def test_vllm_token_ids_match_hf_encode_with_single_bos():
    from transformers import AutoTokenizer

    from positional_probe.generate import encode
    from positional_probe.generate_vllm import prompt_token_ids
    cfg = load_config("configs/tiny_test.yaml")
    tok = AutoTokenizer.from_pretrained(cfg.model.name)
    bos = tok.bos_token
    prompts = [bos + "hello there", "no bos here"]
    ids = prompt_token_ids(tok, prompts)
    assert ids == [encode(tok, p).input_ids for p in prompts]
    assert ids[0].count(tok.bos_token_id) == 1 and ids[1].count(tok.bos_token_id) == 1


@pytest.mark.network
def test_hf_and_vllm_paths_mark_same_too_long(tmp_path):
    from transformers import AutoConfig, AutoTokenizer

    from positional_probe.generate import model_max_len
    cfg = load_config("configs/tiny_test.yaml", {"model.max_prompt_tokens": 150})
    tok = AutoTokenizer.from_pretrained(cfg.model.name)
    run = RunDir(cfg, root=tmp_path)
    items = build_items(cfg, tok)
    vllm_len = model_max_len(AutoConfig.from_pretrained(cfg.model.name))
    from positional_probe.model import load_model
    model, _, _ = load_model(cfg.model)
    hf = prompt_table(cfg, run, tok, max_len=model_max_len(model.config), items=items)
    vl = prompt_table(cfg, run, tok, max_len=vllm_len, items=items)
    assert hf.too_long.tolist() == vl.too_long.tolist()
    assert hf.too_long.any() and not hf.too_long.all()
