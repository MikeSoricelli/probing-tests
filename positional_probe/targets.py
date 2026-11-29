"""Position-bias targets, quality gate and per-run labels (spec sections 5.4 and 6)."""
import numpy as np
import pandas as pd

from positional_probe.config import QualityCfg

QUALITY_REASONS = ("label_mass", "tie")  # the reasons that count toward the drop budget


class DropBudgetError(RuntimeError):
    """Raised when a dataset loses more than the budgeted share of pairs to label_mass or tie drops."""


def add_run_d(logits: pd.DataFrame) -> pd.DataFrame:
    """Add d = first-shown minus second-shown logit (run 1: X first, run 2: Y first)."""
    out = logits.copy()
    x_minus_y = out["logit_x"] - out["logit_y"]
    out["d"] = np.where(out["run"] == 1, x_minus_y, -x_minus_y)
    return out


def _none_if_nan(v):
    return None if v is None or (isinstance(v, float) and np.isnan(v)) else v


def compute_targets(logits: pd.DataFrame, items: pd.DataFrame, quality: QualityCfg) -> pd.DataFrame:
    """One row per pair from the unsteered rows. Dropped pairs have y1=y2=False and slot=None."""
    lg = logits[logits["setting"] == "unsteered"] if "setting" in logits else logits
    have = lg.groupby("item_id")["run"].agg(set)
    missing = sorted(i for i in items["item_id"] if have.get(i, set()) != {1, 2})
    if missing:
        raise ValueError(f"items missing run 1 or run 2 in logits: {missing}")
    lg = add_run_d(lg)
    if "drop_reason" not in lg:
        lg["drop_reason"] = None
    r1 = lg[lg["run"] == 1].set_index("item_id")
    r2 = lg[lg["run"] == 2].set_index("item_id")
    t = items[["item_id", "dataset", "role", "group_key"]].copy()
    ids = t["item_id"]
    gold = items["gold"].to_numpy()
    t["d1"] = r1["d"].reindex(ids).to_numpy()
    t["d2"] = r2["d"].reindex(ids).to_numpy()
    t["p"] = t.d1 + t.d2
    t["c"] = (t.d1 - t.d2) / 2
    t["c_gold"] = np.select([gold == "X", gold == "Y"], [t.c, -t.c], default=np.nan)
    t["abs_c"] = t.c.abs()
    # sign(0) means no verdict, so a zero d in either run is not consistent.
    t["consistent"] = np.sign(t.d1) * np.sign(t.d2) < 0

    ext1 = r1["drop_reason"].reindex(ids).to_numpy()
    ext2 = r2["drop_reason"].reindex(ids).to_numpy()
    for iid, a, b, x1, x2 in zip(ids, ext1, ext2, t.d1, t.d2):
        a, b = _none_if_nan(a), _none_if_nan(b)
        bad = [r for r in (a, b) if r not in (None, "too_long")]
        if bad:
            raise ValueError(f"item {iid}: unknown upstream drop_reason {bad[0]!r}")
        if "too_long" not in (a, b) and (np.isnan(x1) or np.isnan(x2)):
            raise ValueError(f"item {iid}: NaN logits without a too_long drop_reason")
    too_long = np.array([_none_if_nan(a) == "too_long" or _none_if_nan(b) == "too_long" for a, b in zip(ext1, ext2)])
    mass1 = r1["label_mass"].reindex(ids).to_numpy()
    mass2 = r2["label_mass"].reindex(ids).to_numpy()
    low_mass = (mass1 < quality.min_label_mass) | (mass2 < quality.min_label_mass)
    tie = (t.d1 == 0).to_numpy() | (t.d2 == 0).to_numpy()
    # c == 0 has no reference verdict, so it is a near-tie even when eps is 0.
    near = ((t.abs_c < quality.eps) | (t.abs_c == 0)).to_numpy()

    reason = np.full(len(t), None, dtype=object)
    for mask, name in ((near, "near_tie"), (tie, "tie"), (low_mass, "label_mass"), (too_long, "too_long")):
        reason[mask] = name  # later assignments win, giving too_long > label_mass > tie > near_tie
    t["dropped"] = reason != None  # noqa: E711
    t["drop_reason"] = reason

    ok = ~t["dropped"].to_numpy()
    ref_x = (t.c > 0).to_numpy()
    verdict1_x = (t.d1 > 0).to_numpy()
    verdict2_x = (t.d2 < 0).to_numpy()
    t["y1"] = ok & (verdict1_x != ref_x)
    t["y2"] = ok & (verdict2_x != ref_x)
    # Positive run: the first slot was favoured if d_r > 0 (primacy), otherwise the second (recency).
    pos_d = np.where(t["y1"], t.d1, t.d2)
    t["slot"] = pd.Series(np.where(pos_d > 0, "primacy", "recency"), dtype=object).where(t.y1 | t.y2, None)
    return t[["item_id", "dataset", "role", "group_key", "d1", "d2", "p", "c", "c_gold", "abs_c", "consistent",
              "y1", "y2", "slot", "dropped", "drop_reason"]].reset_index(drop=True)


def budget_breaches(targets: pd.DataFrame, budget: float) -> list[tuple[str, float, str]]:
    """(dataset, rate, top_reason) for datasets whose label_mass + tie drop rate exceeds budget."""
    out = []
    for dataset in sorted(targets["dataset"].unique()):
        sub = targets[targets["dataset"] == dataset]
        n_mass = int((sub["drop_reason"] == "label_mass").sum())
        n_tie = int((sub["drop_reason"] == "tie").sum())
        rate = float((n_mass + n_tie) / len(sub))
        if rate > budget:
            out.append((str(dataset), rate, "label_mass" if n_mass >= n_tie else "tie"))
    return out


def eps_sensitivity(targets_raw: pd.DataFrame, grid) -> pd.DataFrame:
    """Pair counts, positives and PC (fraction of pairs picking the same response in both orders) per eps.

    Consistency and positives are recomputed from d1/d2 for each eps, so targets computed with any eps work;
    quality-dropped pairs (too_long, label_mass, tie) are excluded.
    """
    reason = targets_raw["drop_reason"]
    kept = targets_raw[reason.isna() | (reason == "near_tie")]
    c = (kept["d1"] - kept["d2"]) / 2
    rows = []
    for eps in grid:
        sub = kept[(c.abs() >= eps) & (c.abs() > 0)]
        ref_x = ((sub["d1"] - sub["d2"]) / 2 > 0).to_numpy()
        y1 = (sub["d1"] > 0).to_numpy() != ref_x
        y2 = (sub["d2"] < 0).to_numpy() != ref_x
        consistent = (np.sign(sub["d1"]) * np.sign(sub["d2"]) < 0).to_numpy()
        n = len(sub)
        rows.append({"eps": eps, "n_pairs": n, "n_positive_pairs": int((y1 | y2).sum()),
                     "pc": float(consistent.mean()) if n else float("nan")})
    return pd.DataFrame(rows, columns=["eps", "n_pairs", "n_positive_pairs", "pc"])
