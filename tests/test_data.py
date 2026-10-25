import numpy as np
import pytest

from positional_probe.config import Config, DataCfg, ModelCfg
from positional_probe.data import ITEM_COLUMNS, load_items, normalize_judgebench, normalize_rewardbench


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
    df = normalize_rewardbench(rows, np.random.default_rng(0))
    assert len(df) == 200
    assert 70 < (df.gold == "X").sum() < 130
    assert all((df.response_x == "good") == (df.gold == "X"))


@pytest.mark.network
def test_load_items_network_limit():
    cfg = Config(name="t", model=ModelCfg(name="m"), data=DataCfg(limit=5))
    df = load_items(cfg)
    assert list(df.columns) == ITEM_COLUMNS
    assert df.groupby("dataset").size().to_dict() == {"judgebench": 5, "rewardbench": 5}
    assert df.item_id.is_unique
    assert load_items(cfg).item_id.tolist() == df.item_id.tolist()
