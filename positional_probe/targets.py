"""Position-bias targets (spec section 6)."""
import numpy as np
import pandas as pd


def add_run_d(logits: pd.DataFrame) -> pd.DataFrame:
    """Add d = first-shown minus second-shown logit (run 1: X first, run 2: Y first)."""
    out = logits.copy()
    x_minus_y = out["logit_x"] - out["logit_y"]
    out["d"] = np.where(out["run"] == 1, x_minus_y, -x_minus_y)
    return out


def compute_targets(logits: pd.DataFrame, items: pd.DataFrame, min_label_mass: float = 0.5) -> pd.DataFrame:
    have = logits.groupby("item_id")["run"].agg(set)
    missing = sorted(i for i in items["item_id"] if have.get(i, set()) != {1, 2})
    if missing:
        raise ValueError(f"items missing run 1 or run 2 in logits: {missing}")
    lg = add_run_d(logits)
    if "drop_reason" not in lg:
        lg["drop_reason"] = None
    lg["drop_reason"] = lg["drop_reason"].astype(object).where(lg["drop_reason"].notna(), None)
    r1 = lg[lg["run"] == 1].set_index("item_id")
    r2 = lg[lg["run"] == 2].set_index("item_id")
    t = items[["item_id", "dataset", "group_key"]].copy()
    ids = t["item_id"]
    gold = items["gold"].to_numpy()
    t["d1"] = r1["d"].reindex(ids).to_numpy()
    t["d2"] = r2["d"].reindex(ids).to_numpy()
    t["p"] = t.d1 + t.d2
    t["c"] = (t.d1 - t.d2) / 2
    t["c_gold"] = np.where(gold == "X", t.c, -t.c)
    t["abs_c"] = t.c.abs()
    # sign(0) means no verdict, so a zero d in either run is not consistent.
    t["consistent"] = (np.sign(t.d1) * np.sign(t.d2) < 0)
    t["debiased_correct"] = t.c_gold > 0
    low = (r1["label_mass"].reindex(ids).to_numpy() < min_label_mass) | (r2["label_mass"].reindex(ids).to_numpy() < min_label_mass)
    ext = [a if a is not None else b for a, b in zip(r1["drop_reason"].reindex(ids).to_numpy(), r2["drop_reason"].reindex(ids).to_numpy())]
    ext = [None if (e is None or (isinstance(e, float) and np.isnan(e))) else e for e in ext]
    reason = [e if e is not None else ("label_mass" if l else None) for e, l in zip(ext, low)]
    t["dropped"] = [r is not None for r in reason]
    t["drop_reason"] = pd.Series(reason, dtype=object).to_numpy()
    return t.reset_index(drop=True)
