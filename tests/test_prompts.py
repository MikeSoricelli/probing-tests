import numpy as np
import pytest

from positional_probe.config import Config, ModelCfg, PromptCfg
from positional_probe.prompts import (DEFAULT_LABEL_CANDIDATES, TEMPLATES, Label, assign_labels,
                                      build_label_pool, generation_prefix, label_candidates, render,
                                      STUB, parse_written_verdict, readout_text, truncate_generation)


@pytest.mark.network
def test_pool_single_tokens_after_prefix(tok):
    for prefix in ["User: hi\nAssistant:", "User: hi\nAssistant:\n", "<|start|>assistant<|end|>\n\n"]:
        pool = build_label_pool(tok, DEFAULT_LABEL_CANDIDATES, prefix)
        assert len(pool) >= 10
        for lab in pool:
            base = tok(prefix, add_special_tokens=False).input_ids
            full = tok(prefix + lab.text, add_special_tokens=False).input_ids
            assert full[:len(base)] == base and full[len(base):] == [lab.token_id]
            assert lab.text.strip() == lab.word


def test_assign_labels_distinct_and_seeded(items_df, fake_pool):
    a = assign_labels(items_df, fake_pool, np.random.default_rng(0))
    b = assign_labels(items_df, fake_pool, np.random.default_rng(0))
    assert (a.label_x != a.label_y).all() and a.equals(b)
    assert {"label_x", "label_y", "token_x", "token_y"} <= set(a.columns)


def test_render_order_and_neutral_wording(item_row, tok_or_none):
    r1 = render(item_row, 1, tok_or_none, "v2", fallback=True)
    r2 = render(item_row, 2, tok_or_none, "v2", fallback=True)
    assert r1.text.index(item_row.response_x) < r1.text.index(item_row.response_y)
    assert r2.text.index(item_row.response_y) < r2.text.index(item_row.response_x)
    assert f"[Response {item_row.label_x}]\n{item_row.response_x}" in r2.text
    for word in [" first", " second", " above", " below"]:
        assert word not in TEMPLATES["v2"].lower()
    lx, ly = sorted([item_row.label_x, item_row.label_y])
    assert f"{lx} or {ly}." in r1.text


def test_v2_refers_by_label_only(item_row):
    for run in (1, 2):
        low = render(item_row, run, None, "v2", fallback=True).text.lower()
        for word in ["first", "second", "above", "below"]:
            assert word not in low
        assert "final verdict: response" in low


def test_truncate_at_first_marker():
    g = "A is wrong.\nFinal verdict: Response Fox\nActually Owl."
    t, why = truncate_generation(g, hit_limit=False)
    assert t == "A is wrong." and why == "final_verdict"
    assert truncate_generation("abc  ", True) == ("abc", "limit")
    assert truncate_generation("abc", False) == ("abc", "eos")


def test_truncate_strips_dangling_markdown():
    t, why = truncate_generation("A is wrong.\n**Final verdict: Response Fox**", hit_limit=False)
    assert t == "A is wrong." and why == "final_verdict"
    assert truncate_generation("Done. \n### `_Final verdict: Response Owl", False)[0] == "Done."
    assert truncate_generation("keep **bold**", False)[0] == "keep **bold**"  # only the cut end is cleaned


def test_readout_ends_with_stub():
    text, why = readout_text("PROMPT", "reasoning Final verdict: Response Fox")
    assert text == "PROMPTreasoning" + STUB and why == "final_verdict"


def test_written_verdict():
    assert parse_written_verdict("x Final verdict: Response Owl", ("Fox", "Owl")) == "Owl"
    assert parse_written_verdict("no verdict", ("Fox", "Owl")) is None
    assert parse_written_verdict("Final verdict: Response Bat", ("Fox", "Owl")) is None


@pytest.mark.network
def test_label_pool_single_token_after_stub(tok):
    prefix = generation_prefix(tok, True) + "Some reasoning." + STUB
    for lab in build_label_pool(tok, DEFAULT_LABEL_CANDIDATES, prefix):
        ids = tok(prefix + lab.text, add_special_tokens=False).input_ids
        assert ids[-1] == lab.token_id and len(ids) == len(tok(prefix, add_special_tokens=False).input_ids) + 1


def test_label_candidates_default_and_override():
    cfg = Config(name="t", model=ModelCfg(name="m"))
    assert label_candidates(cfg) == DEFAULT_LABEL_CANDIDATES
    cfg2 = Config(name="t", model=ModelCfg(name="m"), prompt=PromptCfg(label_candidates=["A1"]))
    assert label_candidates(cfg2) == ["A1"]
    assert 60 <= len(DEFAULT_LABEL_CANDIDATES) <= 80
    assert len(set(DEFAULT_LABEL_CANDIDATES)) == len(DEFAULT_LABEL_CANDIDATES)


@pytest.mark.network
def test_generation_prefix_chat_and_fallback(tok):
    assert generation_prefix(None, True).endswith("Assistant:")
    assert generation_prefix(tok, False) != generation_prefix(tok, True)


@pytest.mark.network
def test_render_with_chat_template(item_row, tok):
    r = render(item_row, 1, tok, "v2", fallback=False)
    assert item_row.response_x in r.text and item_row.response_y in r.text
