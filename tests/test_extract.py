import numpy as np
import pandas as pd
import pytest
from conftest import render_fixture

from positional_probe.config import load_config
from positional_probe.extract import extract_batch, run_extract
from positional_probe.model import load_model
from positional_probe.runs import RunDir


@pytest.fixture(scope="module")
def tiny():
    return load_model(load_config("configs/tiny_test.yaml").model)


@pytest.mark.network
def test_padding_does_not_change_last_token(tiny):
    model, tok, _ = tiny
    short, long = render_fixture(tok, "short"), render_fixture(tok, "long " * 50)
    pair = [(tok.convert_tokens_to_ids("▁Fox"),) * 2] * 2
    both = extract_batch(model, tok, [short, long], pair, [0, 1])
    alone = extract_batch(model, tok, [short], pair[:1], [0, 1])
    np.testing.assert_allclose(both.acts["last"][0], alone.acts["last"][0], atol=1e-3)
    np.testing.assert_allclose(both.acts["end_first"][0], alone.acts["end_first"][0], atol=1e-3)
    np.testing.assert_allclose(both.acts["end_second"][0], alone.acts["end_second"][0], atol=1e-3)
    np.testing.assert_allclose(both.logit_x[0], alone.logit_x[0], atol=1e-3)
    assert both.acts["last"].shape == (2, 2, 16) and both.acts["last"].dtype == np.float16


@pytest.mark.network
def test_too_long_dropped_not_truncated(tmp_path):
    cfg = load_config("configs/tiny_test.yaml", {"output_dir": str(tmp_path), "model.max_prompt_tokens": 64})
    run = RunDir(cfg)
    run_extract(cfg, run)
    lg = pd.read_parquet(run.file("logits.parquet"))
    assert (lg.drop_reason == "too_long").any()
    idx = pd.read_parquet(run.file("activations/index.parquet"))
    assert set(idx.item_id).isdisjoint(set(lg[lg.drop_reason == "too_long"].item_id))
    assert pd.read_parquet(run.file("targets.parquet")).query("drop_reason == 'too_long'").dropped.all()


@pytest.mark.network
def test_extract_shapes_and_resume(tmp_path):
    cfg = load_config("configs/tiny_test.yaml", {"output_dir": str(tmp_path)})
    run = RunDir(cfg)
    run_extract(cfg, run)
    idx = pd.read_parquet(run.file("activations/index.parquet"))
    a = np.load(run.file("activations/last/layer_00.npy"))
    assert a.shape[0] == len(idx) and a.dtype == np.float16 and set(idx.run) == {1, 2}
    assert run.stage_done("extract")
