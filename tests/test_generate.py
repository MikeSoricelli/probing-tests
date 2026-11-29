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
