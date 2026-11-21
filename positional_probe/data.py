"""Load and normalize JudgeBench and RewardBench Chat into one item table."""
from __future__ import annotations

import numpy as np
import pandas as pd

from positional_probe.config import XY_ASSIGN, Config, rng

ITEM_COLUMNS = ["item_id", "dataset", "source", "group_key", "question",
                "response_x", "response_y", "gold", "meta_split"]
REWARDBENCH_CHAT = ("alpacaeval-easy", "alpacaeval-length", "alpacaeval-hard",
                    "mt-bench-easy", "mt-bench-med")
JUDGEBENCH_SPLITS = ("gpt", "claude")


def group_key(text: str) -> str:
    """Whitespace-collapsed, case-folded text, used to group identical questions."""
    return " ".join(text.split()).casefold()


def normalize_judgebench(rows: list[dict], split: str) -> pd.DataFrame:
    """JudgeBench: X = response_A, Y = response_B; gold from the label."""
    out = [{
        "item_id": f"jb-{split}-{r['pair_id']}",
        "dataset": "judgebench",
        "source": r["source"],
        "group_key": group_key(r["question"]),
        "question": r["question"],
        "response_x": r["response_A"],
        "response_y": r["response_B"],
        "gold": "X" if r["label"] == "A>B" else "Y",
        "meta_split": split,
    } for r in rows]
    return pd.DataFrame(out, columns=ITEM_COLUMNS)


def normalize_rewardbench(rows: list[dict], gen: np.random.Generator) -> pd.DataFrame:
    """RewardBench Chat subsets only; chosen/rejected randomly assigned to X/Y."""
    rows = [r for r in rows if r["subset"] in REWARDBENCH_CHAT]
    chosen_is_x = gen.integers(0, 2, size=len(rows)).astype(bool)
    out = []
    for r, cx in zip(rows, chosen_is_x):
        x, y = (r["chosen"], r["rejected"]) if cx else (r["rejected"], r["chosen"])
        out.append({
            "item_id": f"rb-{r['id']}",
            "dataset": "rewardbench",
            "source": r["subset"],
            "group_key": group_key(r["prompt"]),
            "question": r["prompt"],
            "response_x": x,
            "response_y": y,
            "gold": "X" if cx else "Y",
            "meta_split": r["subset"],
        })
    return pd.DataFrame(out, columns=ITEM_COLUMNS)


def _limit(df: pd.DataFrame, limit: int | None, gen: np.random.Generator) -> pd.DataFrame:
    if limit is None:
        return df
    return df.iloc[gen.permutation(len(df))[:limit]].reset_index(drop=True)


def load_items(cfg: Config) -> pd.DataFrame:
    """Load the datasets named in cfg.data.datasets; apply cfg.data.limit per dataset."""
    from datasets import load_dataset

    # Separate stream for the limit shuffle so X/Y assignment is unaffected by it.
    limit_gen = np.random.default_rng([cfg.seed, XY_ASSIGN, 1])
    frames = []
    if "judgebench" in cfg.data.datasets:
        jb = pd.concat([
            normalize_judgebench(list(load_dataset("ScalerLab/JudgeBench", split=s)), s)
            for s in JUDGEBENCH_SPLITS
        ], ignore_index=True)
        frames.append(_limit(jb, cfg.data.limit, limit_gen))
    if "rewardbench" in cfg.data.datasets:
        rows = list(load_dataset("allenai/reward-bench", split="filtered"))
        rb = normalize_rewardbench(rows, rng(cfg, XY_ASSIGN))
        frames.append(_limit(rb, cfg.data.limit, limit_gen))
    if not frames:
        return pd.DataFrame(columns=ITEM_COLUMNS)
    return pd.concat(frames, ignore_index=True)
