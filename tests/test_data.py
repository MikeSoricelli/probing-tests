import numpy as np
import pytest

from positional_probe.config import Config, DataCfg, ModelCfg
import pandas as pd

from positional_probe.data import (ITEM_COLUMNS, assemble_items, dedup, exclude_test_groups, group_key,
                                   load_items, normalize_judgebench, normalize_mtbench,
                                   normalize_rewardbench, yield_sample)


def test_judgebench_mapping():
    rows = [{"pair_id": "p1", "question": "Q", "response_A": "a", "response_B": "b", "label": "B>A", "source": "mmlu-pro-law"}]
    df = normalize_judgebench(rows, "gpt")
    r = df.iloc[0]
    assert (r.response_x, r.response_y, r.gold) == ("a", "b", "Y")
    assert r.item_id == "jb-gpt-p1" and r.dataset == "judgebench" and list(df.columns) == ITEM_COLUMNS


def test_shared_question_same_group_across_splits():
    a = normalize_judgebench([{"pair_id": "1", "question": "What  is X?\n", "response_A": "a", "response_B": "b", "label": "A>B", "source": "s"}], "gpt")
    b = normalize_judgebench([{"pair_id": "9", "question": "what is x?", "response_A": "c", "response_B": "d", "label": "A>B", "source": "s"}], "claude")
    assert a.group_key[0] == b.group_key[0]


def test_rewardbench_filters_chat_and_randomizes_xy():
    rows = [{"id": i, "prompt": f"q{i}", "chosen": "good", "rejected": "bad", "subset": "alpacaeval-easy"} for i in range(200)]
    rows.append({"id": 999, "prompt": "q", "chosen": "g", "rejected": "b", "subset": "math-prm"})
    df = normalize_rewardbench(rows, "rb-chat", np.random.default_rng(0))
    assert len(df) == 200
    assert (df.dataset == "rb-chat").all() and (df.role == "pool").all()
    assert 70 < (df.gold == "X").sum() < 130
    assert all((df.response_x == "good") == (df.gold == "X"))


@pytest.mark.network
def test_load_items_network_limit():
    cfg = Config(name="t", model=ModelCfg(name="m"), data=DataCfg(limit=5))
    df = load_items(cfg)
    assert list(df.columns) == ITEM_COLUMNS
    assert df.groupby("dataset").size().to_dict() == {
        "judgebench": 5, "mt-bench": 5, "rb-chat": 5, "rb-chat-hard": 5, "rb-reasoning": 5}
    assert df.item_id.is_unique
    assert load_items(cfg).item_id.tolist() == df.item_id.tolist()


def _row(i, subset, prompt="q"):
    return {"id": i, "prompt": prompt, "chosen": "good", "rejected": "bad", "subset": subset}


def test_rewardbench_family_filter():
    rows = [_row(1, "llmbar-natural"), _row(2, "alpacaeval-easy")]
    df = normalize_rewardbench(rows, "rb-chat-hard", np.random.default_rng(0))
    assert df.source.tolist() == ["llmbar-natural"] and df.dataset.tolist() == ["rb-chat-hard"]


def _mt(winner, turn=1, qid=81, a="m1", b="m2", ans=("A resp", "B resp")):
    conv = lambda ans_: [{"role": "user", "content": "Q?"}, {"role": "assistant", "content": ans_},
                         {"role": "user", "content": "follow"}, {"role": "assistant", "content": "t2 " + ans_}]
    return {"question_id": qid, "model_a": a, "model_b": b, "winner": winner, "judge": "j",
            "conversation_a": conv(ans[0]), "conversation_b": conv(ans[1]), "turn": turn}


def test_mtbench_majority_and_ties():
    df = normalize_mtbench([_mt("model_a"), _mt("model_a"), _mt("model_b")])
    assert len(df) == 1
    r = df.iloc[0]
    assert (r.response_x if r.gold == "X" else r.response_y) == "A resp"
    assert {r.response_x, r.response_y} == {"A resp", "B resp"}
    assert len(normalize_mtbench([_mt("model_a"), _mt("model_b")])) == 0
    assert len(normalize_mtbench([_mt("tie")])) == 0
    assert len(normalize_mtbench([_mt("model_a", turn=2)])) == 0


def _gold_resp(df):
    r = df.iloc[0]
    return r.response_x if r.gold == "X" else r.response_y


def test_mtbench_ties_discarded_before_majority():
    df = normalize_mtbench([_mt("model_a"), _mt("model_a")] + [_mt("tie")] * 3)
    assert len(df) == 1 and _gold_resp(df) == "A resp"
    df = normalize_mtbench([_mt("tie"), _mt("tie"), _mt("model_a")])
    assert len(df) == 1 and _gold_resp(df) == "A resp"


def test_mtbench_unordered_pair_merges_votes():
    swapped = _mt("model_b", a="m2", b="m1", ans=("B resp", "A resp"))  # votes for m1
    df = normalize_mtbench([_mt("model_a"), swapped, _mt("model_b")])
    assert len(df) == 1


def _item(item_id, dataset, role, q, x, y, gold="X"):
    return {"item_id": item_id, "dataset": dataset, "role": role, "source": "s", "group_key": group_key(q),
            "question": q, "response_x": x, "response_y": y, "gold": gold, "meta_split": "s"}


def test_dedup_cross_source():
    df = pd.DataFrame([_item("mt-1", "mt-bench", "pool", "Q?", "b", "a", "Y"),
                       _item("rb-1", "rb-chat", "pool", "Q?", "a", "b", "X")], columns=ITEM_COLUMNS)
    out = dedup(df)
    assert out.item_id.tolist() == ["rb-1"]


def test_pool_excludes_judgebench_groups():
    pool = pd.DataFrame([_item("p1", "rb-chat", "pool", "Same Q", "a", "b"),
                         _item("p2", "rb-chat", "pool", "Other", "a", "b")], columns=ITEM_COLUMNS)
    test = pd.DataFrame([_item("t1", "judgebench", "test", "same  q", "c", "d")], columns=ITEM_COLUMNS)
    assert exclude_test_groups(pool, test).item_id.tolist() == ["p2"]


def _family(name, n):
    return [_item(f"{name}-{i}", name, "pool", f"{name} q{i}", "a", "b") for i in range(n)]


def test_yield_sample_stratified():
    fams = ["rb-chat", "rb-chat-hard", "rb-reasoning", "mt-bench"]
    items = pd.DataFrame(sum((_family(f, 1000) for f in fams), []), columns=ITEM_COLUMNS)
    out = yield_sample(items, 500, 100, np.random.default_rng(0))
    assert out.groupby("dataset").size().to_dict() == {f: 125 for f in fams}
    small = pd.DataFrame(_family("rb-chat", 50) + sum((_family(f, 1000) for f in fams[1:]), []),
                         columns=ITEM_COLUMNS)
    counts = yield_sample(small, 500, 100, np.random.default_rng(0)).groupby("dataset").size().to_dict()
    assert counts == {"rb-chat": 50, "rb-chat-hard": 150, "rb-reasoning": 150, "mt-bench": 150}


def test_yield_sample_remainder_and_test_pairs():
    items = pd.DataFrame(_family("rb-chat", 100) + _family("mt-bench", 300)
                         + [_item(f"t{i}", "judgebench", "test", f"t{i}", "a", "b") for i in range(150)],
                         columns=ITEM_COLUMNS)
    out = yield_sample(items, 101, 100, np.random.default_rng(0))
    counts = out.groupby("dataset").size().to_dict()
    assert counts == {"judgebench": 100, "mt-bench": 51, "rb-chat": 50}


def test_assemble_items_dedups_excludes_and_samples():
    cfg = Config(name="t", model=ModelCfg(name="m"), data=DataCfg(sample="yield"))
    frames = [pd.DataFrame(_family("rb-chat", 3) + [_item("leak", "rb-chat", "pool", "jb q", "a", "b")],
                           columns=ITEM_COLUMNS),
              pd.DataFrame([_item("t1", "judgebench", "test", "JB Q", "c", "d")], columns=ITEM_COLUMNS)]
    out = assemble_items(frames, cfg)
    assert "leak" not in out.item_id.tolist() and len(out) == 4
