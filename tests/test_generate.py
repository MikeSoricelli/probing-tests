import pandas as pd
import pytest

from positional_probe.config import load_config
from positional_probe.generate import GEN_COLUMNS, generate_hf, prompt_table, run_generate
from positional_probe.model import load_model
from positional_probe.runs import RunDir


@pytest.fixture(scope="module")
def tiny():
    return load_model(load_config("configs/tiny_test.yaml").model)


@pytest.mark.network
def test_greedy_deterministic_and_padding_invariant(tiny):
    model, tok, _ = tiny
    prompts = ["short prompt", "a much longer prompt " * 20]
    both = generate_hf(model, tok, prompts, max_new_tokens=8, batch_size=2)
    again = generate_hf(model, tok, prompts, max_new_tokens=8, batch_size=2)
    alone = [generate_hf(model, tok, [p], max_new_tokens=8, batch_size=1)[0] for p in prompts]
    assert both == again
    assert [b[0] for b in both] == [a[0] for a in alone]


@pytest.mark.network
def test_hook_factory_gets_original_indices(tiny):
    model, tok, _ = tiny
    prompts = ["x " * 30, "y", "z z"]
    seen = []

    def factory(idx):
        seen.append(list(idx))
        return None

    generate_hf(model, tok, prompts, max_new_tokens=2, batch_size=2, hook_factory=factory)
    assert sorted(i for b in seen for i in b) == [0, 1, 2]
    assert [1, 2] in seen  # the two shortest are batched together, reported as original indices


@pytest.mark.network
def test_sampled_reproducible(tiny):
    model, tok, _ = tiny
    kw = dict(max_new_tokens=6, batch_size=2, do_sample=True, temperature=1.0, seed=3)
    assert generate_hf(model, tok, ["hello", "world"], **kw) == generate_hf(model, tok, ["hello", "world"], **kw)


@pytest.mark.network
def test_generate_stage_schema(tmp_path, tiny):
    cfg = load_config("configs/tiny_test.yaml")
    run = RunDir(cfg, root=tmp_path)
    run_generate(cfg, run)
    gens = pd.read_parquet(run.file("generations.parquet"))
    assert list(gens.columns) == GEN_COLUMNS
    assert run.stage_done("generate")
    assert (gens.engine == "hf").all()
    items = pd.read_parquet(run.file("items.parquet"))
    uns = gens[gens.setting == "unsteered"]
    assert not uns.duplicated(["item_id", "run"]).any()
    _, tok, _ = tiny
    table = prompt_table(cfg, run, tok, max_len=tiny[0].config.max_position_embeddings)
    assert len(table) == 2 * len(items)
    assert set(map(tuple, uns[["item_id", "run"]].values)) == set(
        map(tuple, table[~table.too_long][["item_id", "run"]].values))
    sampled = gens[gens.setting.str.startswith("sampled-")]
    n_pool = int((items.role == "pool").sum())
    assert len(sampled) == min(cfg.eval.sampled_n, n_pool) * 2 * cfg.eval.sampled_k
    assert set(sampled.item_id) <= set(items[items.role == "pool"].item_id)
    assert (gens.n_gen_tokens <= cfg.generate.max_new_tokens).all()


@pytest.mark.network
def test_too_long_not_generated(tmp_path, tiny):
    cfg = load_config("configs/tiny_test.yaml", {"model.max_prompt_tokens": 64})
    run = RunDir(cfg, root=tmp_path)
    run_generate(cfg, run)
    gens = pd.read_parquet(run.file("generations.parquet"))
    _, tok, _ = tiny
    table = prompt_table(cfg, run, tok)
    assert table.too_long.any()
    long_keys = set(map(tuple, table[table.too_long][["item_id", "run"]].values))
    assert not long_keys & set(map(tuple, gens[["item_id", "run"]].values))


# ---------------------------------------------------------------- steered batches (Task 15 carry-overs)

def _distinct_deltas(model, n, scale=40.0):
    import torch
    g = torch.Generator().manual_seed(0)
    return torch.randn(n, model.config.hidden_size, generator=g) * scale


@pytest.mark.network
def test_steered_batches_match_per_prompt_runs(tiny):
    from conftest import render_fixture

    from positional_probe.steer import steering_factories
    model, tok, _ = tiny
    prompts = [render_fixture(tok, "x " * k).text for k in (1, 25, 7, 60, 3)]
    deltas = _distinct_deltas(model, len(prompts))
    gen_f, _ = steering_factories(model, 1, deltas)
    batched = generate_hf(model, tok, prompts, max_new_tokens=8, batch_size=2, hook_factory=gen_f)
    for i, p in enumerate(prompts):
        one_f, _ = steering_factories(model, 1, deltas[i:i + 1])
        assert batched[i][0] == generate_hf(model, tok, [p], max_new_tokens=8, batch_size=1, hook_factory=one_f)[0][0]
    assert batched != generate_hf(model, tok, prompts, max_new_tokens=8, batch_size=2)


@pytest.mark.network
def test_decode_steps_inside_generate_are_steered(tiny):
    import contextlib

    import torch

    from positional_probe.model import get_layers
    from positional_probe.steer import steer_hook
    model, tok, _ = tiny
    prompts = ["short", "a longer prompt " * 5, "mid prompt here"]
    deltas = _distinct_deltas(model, 3, 5.0)
    seen = []  # (batch idx, unsteered output, steered output) per forward pass

    def _out(out):
        return (out[0] if isinstance(out, tuple) else out).detach().clone()

    @contextlib.contextmanager
    def factory(idx):
        layer, rec = get_layers(model)[1], {}

        def before(_m, _i, out):  # registered before the steer hook: sees the unsteered output
            rec["pre"] = _out(out)

        def after(_m, _i, out):   # registered after it: sees the steered output
            seen.append((idx, rec["pre"], _out(out)))

        h1 = layer.register_forward_hook(before)
        try:
            with steer_hook(model, 1, deltas[idx], None):
                h2 = layer.register_forward_hook(after)
                try:
                    yield
                finally:
                    h2.remove()
        finally:
            h1.remove()

    generate_hf(model, tok, prompts, max_new_tokens=5, batch_size=2, hook_factory=factory)
    decode = [(idx, pre, post) for idx, pre, post in seen if pre.shape[1] == 1]
    assert len(decode) >= 2 * 4  # each of the two batches has max_new_tokens - 1 decode steps
    for idx, pre, post in decode:
        torch.testing.assert_close(post[:, 0] - pre[:, 0], deltas[idx], atol=1e-4, rtol=1e-4)


def test_merge_generate_records_model_dims(tmp_path, monkeypatch):
    """Chunk sidecars carry no n_layers/d_model, so the merge must write them (probe defaults depend on them)."""
    import json
    from types import SimpleNamespace

    import transformers

    from positional_probe.generate import merge_generate
    from positional_probe.shard import write_chunk

    cfg = load_config("configs/tiny_test.yaml", {"output_dir": str(tmp_path)})
    run = RunDir(cfg)
    for k in (0, 1):
        write_chunk(run, "generate", k, 2, pd.DataFrame([{c: None for c in GEN_COLUMNS}]),
                    {"model": cfg.model.name, "quant": "none", "dtype": "float32", "engine": "hf",
                     "config_hash": run.hash, "n_layers": 2, "d_model": 16})
    monkeypatch.setattr(transformers.AutoConfig, "from_pretrained",
                        lambda name: SimpleNamespace(num_hidden_layers=7, hidden_size=48))
    merge_generate(cfg, run, 2)
    meta = json.loads((run.path / "metadata.json").read_text())
    assert meta["n_layers"] == 7 and meta["d_model"] == 48
    assert meta["model"] == cfg.model.name and meta["quant"] == "none"


def test_hf_rows_hit_limit_means_cut_by_the_limit():
    from positional_probe.generate import _rows

    table = pd.DataFrame({"item_id": ["a", "a", "a"], "run": [1, 2, 1]})
    outs = [("r Final verdict: Response Fox more", 16, True), ("rambling", 16, True), ("short", 3, False)]
    rows = _rows(table, {"a": ("Fox", "Owl")}, outs, "unsteered")
    assert [r["stop_reason"] for r in rows] == ["final_verdict", "limit", "eos"]
    assert [r["hit_limit"] for r in rows] == [False, True, False]
