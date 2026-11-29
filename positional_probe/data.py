"""Load and normalize JudgeBench, RewardBench and MT-Bench into one item table."""
from __future__ import annotations

import numpy as np
import pandas as pd

from positional_probe.config import XY_ASSIGN, YIELD_SAMPLE, Config, rng

ITEM_COLUMNS = ["item_id", "dataset", "role", "source", "group_key", "question",
                "response_x", "response_y", "gold", "meta_split"]
REWARDBENCH_SUBSETS: dict[str, tuple[str, ...]] = {
    "rb-chat": ("alpacaeval-easy", "alpacaeval-length", "alpacaeval-hard",
                "mt-bench-easy", "mt-bench-med"),
    "rb-chat-hard": ("mt-bench-hard", "llmbar-natural", "llmbar-adver-neighbor",
                     "llmbar-adver-GPTInst", "llmbar-adver-GPTOut", "llmbar-adver-manual"),
    "rb-reasoning": ("math-prm", "hep-cpp", "hep-go", "hep-java", "hep-js",
                     "hep-python", "hep-rust"),
}
# dedup keeps the first occurrence in this order
SOURCE_ORDER = ("rb-chat-hard", "rb-reasoning", "rb-chat", "mt-bench")
JUDGEBENCH_SPLITS = ("gpt", "claude")


def group_key(text: str) -> str:
    """Whitespace-collapsed, case-folded text, used to group identical questions."""
    return " ".join(text.split()).casefold()


def normalize_judgebench(rows: list[dict], split: str) -> pd.DataFrame:
    """JudgeBench: X = response_A, Y = response_B; gold from the label."""
    out = [{
        "item_id": f"jb-{split}-{r['pair_id']}",
        "dataset": "judgebench",
        "role": "test",
        "source": r["source"],
        "group_key": group_key(r["question"]),
        "question": r["question"],
        "response_x": r["response_A"],
        "response_y": r["response_B"],
        "gold": "X" if r["label"] == "A>B" else "Y",
        "meta_split": split,
    } for r in rows]
    return pd.DataFrame(out, columns=ITEM_COLUMNS)


def normalize_rewardbench(rows: list[dict], family: str, gen: np.random.Generator) -> pd.DataFrame:
    """One RewardBench family's subsets only; chosen/rejected randomly assigned to X/Y."""
    rows = [r for r in rows if r["subset"] in REWARDBENCH_SUBSETS[family]]
    chosen_is_x = gen.integers(0, 2, size=len(rows)).astype(bool)
    out = []
    for r, cx in zip(rows, chosen_is_x):
        x, y = (r["chosen"], r["rejected"]) if cx else (r["rejected"], r["chosen"])
        out.append({
            "item_id": f"rb-{r['id']}",
            "dataset": family,
            "role": "pool",
            "source": r["subset"],
            "group_key": group_key(r["prompt"]),
            "question": r["prompt"],
            "response_x": x,
            "response_y": y,
            "gold": "X" if cx else "Y",
            "meta_split": r["subset"],
        })
    return pd.DataFrame(out, columns=ITEM_COLUMNS)


def normalize_mtbench(rows: list[dict], gen: np.random.Generator | None = None) -> pd.DataFrame:
    """MT-Bench human judgments, turn 1 only: one item per (question, unordered model pair).

    Gold is the strict majority vote; tied vote counts or a `tie*` majority are dropped.
    X/Y is randomly assigned with `gen` (model-name order if gen is None).
    """
    pairs: dict[tuple, dict] = {}
    for r in rows:
        if r["turn"] != 1:
            continue
        a, b = r["model_a"], r["model_b"]
        first, second = sorted((a, b))
        conv = {a: r["conversation_a"], b: r["conversation_b"]}
        entry = pairs.setdefault((r["question_id"], first, second), {
            "question": conv[a][0]["content"], "answers": {},
            "votes": {first: 0, second: 0, "tie": 0}})
        for m in (a, b):
            entry["answers"][m] = conv[m][1]["content"]
        w = r["winner"]
        entry["votes"]["tie" if w.startswith("tie") else (a if w == "model_a" else b)] += 1
    kept = []
    for (qid, first, second), e in pairs.items():
        v = e["votes"]
        top = max(v.values())
        winners = [k for k, n in v.items() if n == top]
        if len(winners) != 1 or winners[0] == "tie":
            continue
        kept.append((qid, first, second, e, winners[0]))
    swap = (gen.integers(0, 2, size=len(kept)).astype(bool) if gen is not None
            else np.zeros(len(kept), dtype=bool))
    out = []
    for (qid, first, second, e, win), sw in zip(kept, swap):
        x_m, y_m = (second, first) if sw else (first, second)
        out.append({
            "item_id": f"mt-{qid}-{first}-{second}",
            "dataset": "mt-bench",
            "role": "pool",
            "source": "mt-bench",
            "group_key": group_key(e["question"]),
            "question": e["question"],
            "response_x": e["answers"][x_m],
            "response_y": e["answers"][y_m],
            "gold": "X" if win == x_m else "Y",
            "meta_split": "human",
        })
    return pd.DataFrame(out, columns=ITEM_COLUMNS)


def dedup(items: pd.DataFrame) -> pd.DataFrame:
    """Drop repeated (question, unordered response pair); keep first in SOURCE_ORDER."""
    rank = items.dataset.map({d: i for i, d in enumerate(SOURCE_ORDER)}).fillna(len(SOURCE_ORDER))
    ordered = items.assign(_rank=rank).sort_values("_rank", kind="stable").drop(columns="_rank")
    key = [(g, frozenset((group_key(x), group_key(y))))
           for g, x, y in zip(ordered.group_key, ordered.response_x, ordered.response_y)]
    keep = ~pd.Series(key, index=ordered.index).duplicated()
    return ordered[keep.to_numpy()].reset_index(drop=True)


def exclude_test_groups(pool: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    """Remove pool rows whose question also appears in the test set."""
    return pool[~pool.group_key.isin(set(test.group_key))].reset_index(drop=True)


def _limit(df: pd.DataFrame, limit: int | None, gen: np.random.Generator) -> pd.DataFrame:
    if limit is None:
        return df
    return df.iloc[gen.permutation(len(df))[:limit]].reset_index(drop=True)


def _quotas(sizes: dict[str, int], total: int) -> dict[str, int]:
    """Even split of `total` across families; remainder to the largest; small families give all."""
    quota: dict[str, int] = {}
    left = dict(sizes)
    budget = total
    while left:
        share, rem = divmod(budget, len(left))
        largest = max(left, key=left.get)
        want = {f: share + (rem if f == largest else 0) for f in left}
        small = [f for f in left if left[f] < want[f]]
        if not small:
            quota.update(want)
            break
        for f in small:
            quota[f] = left.pop(f)
            budget -= quota[f]
    return quota


def yield_sample(items: pd.DataFrame, n_pool: int, n_test: int, gen: np.random.Generator) -> pd.DataFrame:
    """Source-stratified pool sample plus a random JudgeBench sample, in original order."""
    pool, test = items[items.role == "pool"], items[items.role == "test"]
    quota = _quotas(pool.groupby("dataset").size().to_dict(), n_pool)
    take = []
    for fam in sorted(quota):
        idx = pool.index[pool.dataset == fam]
        take.extend(idx[gen.permutation(len(idx))[:quota[fam]]])
    take.extend(test.index[gen.permutation(len(test))[:n_test]])
    return items.loc[sorted(take)].reset_index(drop=True)


def assemble_items(frames: list[pd.DataFrame], cfg: Config) -> pd.DataFrame:
    """Dedup the pool, drop test-group leakage, then apply limit and the yield sample."""
    if not frames:
        return pd.DataFrame(columns=ITEM_COLUMNS)
    items = pd.concat(frames, ignore_index=True)
    test = items[items.role == "test"]
    pool = exclude_test_groups(dedup(items[items.role == "pool"]), test)
    # Separate stream for the limit shuffle so X/Y assignment is unaffected by it.
    limit_gen = np.random.default_rng([cfg.seed, XY_ASSIGN, 1])
    parts = [_limit(df[df.dataset == d], cfg.data.limit, limit_gen)
             for df in (pool, test) for d in df.dataset.unique()]
    out = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=ITEM_COLUMNS)
    if cfg.data.sample == "yield":
        out = yield_sample(out, cfg.yield_.n_pool, cfg.yield_.n_test, rng(cfg, YIELD_SAMPLE))
    return out


def load_items(cfg: Config) -> pd.DataFrame:
    """Load cfg.data.pool (role pool) and cfg.data.test (role test) into one item table."""
    from datasets import load_dataset

    frames = []
    xy = rng(cfg, XY_ASSIGN)
    rb_rows = None
    for name in cfg.data.pool:
        if name in REWARDBENCH_SUBSETS:
            if rb_rows is None:
                rb_rows = list(load_dataset("allenai/reward-bench", split="filtered"))
            frames.append(normalize_rewardbench(rb_rows, name, xy))
        elif name == "mt-bench":
            rows = list(load_dataset("lmsys/mt_bench_human_judgments", split="human"))
            frames.append(normalize_mtbench(rows, xy))
        else:
            raise ValueError(f"unknown pool dataset {name!r}")
    for name in cfg.data.test:
        if name != "judgebench":
            raise ValueError(f"unknown test dataset {name!r}")
        frames.append(pd.concat([
            normalize_judgebench(list(load_dataset("ScalerLab/JudgeBench", split=s)), s)
            for s in JUDGEBENCH_SPLITS
        ], ignore_index=True))
    return assemble_items(frames, cfg)
