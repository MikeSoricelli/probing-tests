import contextlib

import numpy as np
import pandas as pd
import pytest
import torch
from conftest import render_fixture

from positional_probe.config import load_config
from positional_probe.extract import extract_batch, merge_extract, run_extract
from positional_probe.generate import encode, run_generate
from positional_probe.model import load_model
from positional_probe.prompts import STUB
from positional_probe.runs import RunDir


@pytest.fixture(scope="module")
def tiny():
    return load_model(load_config("configs/tiny_test.yaml").model)


def _pair(tok):
    return (tok.convert_tokens_to_ids("▁Fox"), tok.convert_tokens_to_ids("▁Owl"))


def _batch_inputs(tok):
    prompts = [render_fixture(tok, "short").text, render_fixture(tok, "long " * 50).text]
    conts = [" some reasoning" + STUB, STUB]
    return prompts, conts, [_pair(tok)] * 2


def _ids(tok, prompt, cont):
    return encode(tok, prompt).input_ids + tok(cont, add_special_tokens=False).input_ids


@pytest.mark.network
def test_pre_and_readout_indices_under_padding(tiny):
    model, tok, _ = tiny
    prompts, conts, pairs = _batch_inputs(tok)
    both = extract_batch(model, tok, prompts, conts, pairs, [0, 1])
    for i in range(2):
        alone = extract_batch(model, tok, prompts[i:i + 1], conts[i:i + 1], pairs[:1], [0, 1])
        for pos in ("pre", "readout"):
            np.testing.assert_allclose(both.acts[pos][i], alone.acts[pos][0], atol=1e-3)
        np.testing.assert_allclose(both.logit_x[i], alone.logit_x[0], atol=1e-3)
        # `pre` is the activation at the last prompt token when the prompt runs alone
        pre_only = extract_batch(model, tok, prompts[i:i + 1], [""], pairs[:1], [0, 1])
        np.testing.assert_allclose(both.acts["pre"][i], pre_only.acts["readout"][0], atol=1e-3)
    assert both.n_prompt_tokens.tolist() == [len(encode(tok, p).input_ids) for p in prompts]
    assert both.acts["pre"].shape == (2, 2, 16) and both.acts["pre"].dtype == np.float16
    stub_n = len(tok(STUB, add_special_tokens=False).input_ids)
    assert both.reasoning_tokens.tolist() == [
        len(tok(c, add_special_tokens=False).input_ids) - stub_n for c in conts]


@pytest.mark.network
def test_readout_logits_follow_stub(tiny):
    model, tok, _ = tiny
    prompts, conts, pairs = _batch_inputs(tok)
    out = extract_batch(model, tok, prompts, conts, pairs, [0])
    for i in range(2):
        ids = torch.tensor([_ids(tok, prompts[i], conts[i])])
        with torch.inference_mode():
            logits = model(input_ids=ids).logits[0, -1].float()
        probs = torch.softmax(logits, -1)
        fox, owl = pairs[i]
        np.testing.assert_allclose(out.logit_x[i], logits[fox].item(), atol=1e-4)
        np.testing.assert_allclose(out.logit_y[i], logits[owl].item(), atol=1e-4)
        np.testing.assert_allclose(out.label_mass[i], (probs[fox] + probs[owl]).item(), atol=1e-5)


@pytest.mark.network
def test_hook_factory_gets_original_indices_and_pre_positions(tiny):
    model, tok, _ = tiny
    prompts = [render_fixture(tok, "x " * 30).text, render_fixture(tok, "y").text, render_fixture(tok, "z z").text]
    conts = [STUB] * 3
    seen = []

    def factory(batch_idx, pre_idx):
        seen.append((list(batch_idx), pre_idx.tolist()))
        return contextlib.nullcontext()

    extract_batch(model, tok, prompts, conts, [_pair(tok)] * 3, [0], hook_factory=factory, batch_size=2)
    assert sorted(i for b, _ in seen for i in b) == [0, 1, 2]
    n_prompt = [len(encode(tok, p).input_ids) for p in prompts]
    n_total = [n + len(tok(STUB, add_special_tokens=False).input_ids) for n in n_prompt]
    for idx, pre in seen:
        width = max(n_total[i] for i in idx)
        assert pre == [width - n_total[i] + n_prompt[i] - 1 for i in idx]
    assert any(set(idx) == {1, 2} for idx, _ in seen)  # the two shortest share a batch


@pytest.mark.network
def test_overlong_readout_raises_with_names(tiny):
    model, tok, _ = tiny
    limit = model.config.max_position_embeddings
    prompts = [render_fixture(tok, "a").text]
    with pytest.raises(ValueError, match="item-7 run 2"):
        extract_batch(model, tok, prompts, ["word " * limit + STUB], [_pair(tok)], [0], names=["item-7 run 2"])


def _generated(tmp_path, name, **overrides):
    cfg = load_config("configs/tiny_test.yaml", {"output_dir": str(tmp_path), "name": name, **overrides})
    run = RunDir(cfg)
    run_generate(cfg, run)
    return cfg, run


@pytest.mark.network
def test_extract_stage_outputs(tmp_path, tiny):
    cfg, run = _generated(tmp_path, "full")
    meta_before = (run.path / "metadata.json").read_text()
    run_extract(cfg, run)
    assert (run.path / "metadata.json").read_text() == meta_before
    assert run.stage_done("extract")
    lg = pd.read_parquet(run.file("logits.parquet"))
    gens = pd.read_parquet(run.file("generations.parquet"))
    items = pd.read_parquet(run.file("items.parquet"))
    assert list(lg.columns) == ["item_id", "run", "setting", "logit_x", "logit_y", "label_mass",
                                "n_prompt_tokens", "reasoning_tokens", "hit_limit", "stop_reason",
                                "written_verdict", "written_agrees", "drop_reason"]
    uns = lg[lg.setting == "unsteered"]
    assert len(uns) == 2 * len(items)
    assert len(lg) == len(uns) + int(gens.setting.str.startswith("sampled-").sum())
    kept = uns[uns.drop_reason.isna()]
    assert kept.logit_x.notna().all() and lg.label_mass.dropna().between(0, 1).all()
    assert (kept.reasoning_tokens >= 0).all()
    agrees = lg.dropna(subset=["written_agrees"])
    assert (agrees.written_verdict.notna()).all()
    # sampled rows carry logits but no activations; the index lists unsteered rows only
    idx = pd.read_parquet(run.file("activations/index.parquet"))
    assert list(idx.columns) == ["row", "item_id", "run"] and len(idx) == len(kept)
    for pos in ("pre", "readout"):
        a = np.load(run.file(f"activations/{pos}/layer_00.npy"))
        assert a.shape == (len(idx), 16) and a.dtype == np.float16
    assert len(pd.read_parquet(run.file("targets.parquet"))) == len(items)


@pytest.mark.network
def test_too_long_rows_kept_with_nan_logits(tmp_path):
    cfg, run = _generated(tmp_path, "long", **{"model.max_prompt_tokens": 64})
    run_extract(cfg, run)
    lg = pd.read_parquet(run.file("logits.parquet"))
    tl = lg[lg.drop_reason == "too_long"]
    assert len(tl) and tl.logit_x.isna().all() and (tl.setting == "unsteered").all()
    idx = pd.read_parquet(run.file("activations/index.parquet"))
    assert set(zip(idx.item_id, idx.run)).isdisjoint(set(zip(tl.item_id, tl.run)))
    assert pd.read_parquet(run.file("targets.parquet")).query("drop_reason == 'too_long'").dropped.all()


@pytest.mark.network
def test_extract_requires_generate_outputs(tmp_path):
    cfg = load_config("configs/tiny_test.yaml", {"output_dir": str(tmp_path)})
    with pytest.raises(FileNotFoundError, match="generate"):
        run_extract(cfg, RunDir(cfg))


@pytest.mark.network
def test_overlong_readout_raises_naming_item(tmp_path, monkeypatch):
    cfg, run = _generated(tmp_path, "over")
    gens = pd.read_parquet(run.file("generations.parquet"))
    gens.loc[0, "text"] = "word " * 4000
    gens.to_parquet(run.file("generations.parquet"))
    with pytest.raises(ValueError, match=str(gens.loc[0, "item_id"])):
        run_extract(cfg, run)


@pytest.mark.network
def test_sharded_extract_matches_unsharded(tmp_path):
    cfg, run = _generated(tmp_path / "a", "u")
    run_extract(cfg, run)
    cfg_s = load_config("configs/tiny_test.yaml", {"output_dir": str(tmp_path / "b"), "name": "u"})
    run_s = RunDir(cfg_s)
    for f in ("items.parquet", "generations.parquet", "metadata.json"):
        (run_s.path / f).write_bytes((run.path / f).read_bytes())
    for k in (0, 1):
        run_extract(cfg_s, run_s, shard=(k, 2))
    assert not run_s.stage_done("extract")
    merge_extract(cfg_s, run_s, 2)
    assert run_s.stage_done("extract")

    key = ["item_id", "run", "setting"]
    a = pd.read_parquet(run.file("logits.parquet")).sort_values(key).reset_index(drop=True)
    b = pd.read_parquet(run_s.file("logits.parquet")).sort_values(key).reset_index(drop=True)
    assert list(a.columns) == list(b.columns) and a[key].equals(b[key])
    for col in ("logit_x", "logit_y", "label_mass"):
        np.testing.assert_allclose(a[col].to_numpy(float), b[col].to_numpy(float), atol=1e-4, equal_nan=True)
    ia = pd.read_parquet(run.file("activations/index.parquet"))
    ib = pd.read_parquet(run_s.file("activations/index.parquet"))
    assert sorted(zip(ia.item_id, ia.run)) == sorted(zip(ib.item_id, ib.run))
    assert ib.row.tolist() == list(range(len(ib)))
    for pos in ("pre", "readout"):
        for layer in (0, 1):
            fa = np.load(run.file(f"activations/{pos}/layer_{layer:02d}.npy"))
            fb = np.load(run_s.file(f"activations/{pos}/layer_{layer:02d}.npy"))
            ra = dict(zip(zip(ia.item_id, ia.run), fa))
            for key_, vec in zip(zip(ib.item_id, ib.run), fb):
                np.testing.assert_allclose(vec.astype(float), ra[key_].astype(float), atol=2e-3)
    ta = pd.read_parquet(run.file("targets.parquet")).sort_values("item_id").reset_index(drop=True)
    tb = pd.read_parquet(run_s.file("targets.parquet")).sort_values("item_id").reset_index(drop=True)
    assert ta[["item_id", "dropped"]].equals(tb[["item_id", "dropped"]])


def _fake_load_model(n_layers):
    from positional_probe.model import ModelMeta

    def fake(cfg):
        return None, None, ModelMeta(cfg.name, "none", cfg.dtype, n_layers, 16)  # no forward pass possible
    return fake


@pytest.mark.parametrize("overrides, message", [
    ({"probe.layers": [0]}, "primary layer 2"),                         # primary = n_layers // 2 = 2
    ({"probe.layers": [2, 4]}, "outside"),
    ({"probe.primary_layer": 7}, "primary layer 7"),
])
def test_run_extract_checks_layers_right_after_model_load(tmp_path, monkeypatch, overrides, message):
    from positional_probe.config import LayerSelectionError
    monkeypatch.setattr("positional_probe.extract.load_model", _fake_load_model(4))
    cfg = load_config("configs/tiny_test.yaml", {"output_dir": str(tmp_path), **overrides})
    with pytest.raises(LayerSelectionError, match=message):
        run_extract(cfg, RunDir(cfg))


def test_extract_is_registered_as_shardable():
    from positional_probe.cli import SHARDABLE
    assert SHARDABLE["extract"] == (run_extract, merge_extract)


@pytest.mark.network
def test_yield_mode_extract_masks_judgebench_labels(tmp_path):
    cfg, run = _generated(tmp_path, "yield", **{"data.sample": "yield"})
    run_extract(cfg, run)
    t = pd.read_parquet(run.file("targets.parquet"))
    test, pool = t[t.role == "test"], t[t.role == "pool"]
    assert len(test) > 0 and len(pool) > 0
    for col in ("y1", "y2", "slot", "consistent", "c", "c_gold", "p"):
        assert test[col].isna().all(), col
    assert pool.c.notna().all() and pool.y1.notna().all()


@pytest.mark.network
def test_steered_readout_batches_match_per_prompt_runs(tiny):
    from positional_probe.steer import steering_factories
    model, tok, _ = tiny
    prompts = [render_fixture(tok, "x " * k).text for k in (1, 25, 7, 60, 3)]
    conts = [" r" * k + STUB for k in (4, 0, 9, 2, 6)]
    pairs = [_pair(tok)] * len(prompts)
    deltas = torch.randn(len(prompts), model.config.hidden_size, generator=torch.Generator().manual_seed(0)) * 5
    _, read_f = steering_factories(model, 1, deltas)
    batched = extract_batch(model, tok, prompts, conts, pairs, [1], hook_factory=read_f, batch_size=2)
    plain = extract_batch(model, tok, prompts, conts, pairs, [1], batch_size=2)
    assert not np.allclose(batched.logit_x, plain.logit_x)
    for i in range(len(prompts)):
        _, one_f = steering_factories(model, 1, deltas[i:i + 1])
        alone = extract_batch(model, tok, prompts[i:i + 1], conts[i:i + 1], pairs[:1], [1], hook_factory=one_f)
        np.testing.assert_allclose(batched.logit_x[i], alone.logit_x[0], atol=1e-4)
        np.testing.assert_allclose(batched.logit_y[i], alone.logit_y[0], atol=1e-4)
