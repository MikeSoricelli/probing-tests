import json

import numpy as np
import pandas as pd
import pytest

from positional_probe import cli
from positional_probe.config import QualityCfg, YieldCfg
from positional_probe.runs import RunDir
from positional_probe.yield_check import mask_test_labels, write_yield, yield_markdown, yield_summary

Q = QualityCfg()
Y = YieldCfg()
TEST_KEYS = {"label_mass", "quality_drop_rate", "too_long_rate", "mean_reasoning_tokens", "hit_limit_rate",
             "stop_final_verdict", "stop_limit", "stop_eos", "written_verdict_share", "written_agreement"}


def _pairs(dataset, role, n, pos_primacy=0, pos_recency=0, drops=(), start=0):
    """n pairs; the first pos_* are positives, `drops` is a list of drop reasons applied next."""
    rows = []
    for i in range(n):
        slot, reason = None, None
        if i < pos_primacy:
            slot = "primacy"
        elif i < pos_primacy + pos_recency:
            slot = "recency"
        elif i - pos_primacy - pos_recency < len(drops):
            reason = drops[i - pos_primacy - pos_recency]
        pos = slot is not None
        rows.append({"item_id": f"{dataset}-{start + i}", "dataset": dataset, "role": role,
                     "group_key": f"{dataset}-{start + i}", "d1": 1.0, "d2": 1.0, "p": 2.0, "c": 0.0,
                     "c_gold": 0.0, "abs_c": 0.0, "consistent": not pos and reason is None,
                     "y1": pos, "y2": False, "slot": slot, "dropped": reason is not None,
                     "drop_reason": reason})
    return pd.DataFrame(rows)


def _logits(targets, mass=0.97, tokens=100, hit=False):
    rows = [{"item_id": i, "run": r, "setting": "unsteered", "label_mass": mass, "reasoning_tokens": tokens,
             "hit_limit": hit, "stop_reason": "limit" if hit else "final_verdict", "written_verdict": "Fox",
             "written_agrees": True} for i in targets.item_id for r in (1, 2)]
    return pd.DataFrame(rows)


def _summary(parts, sizes, mass=0.97, ycfg=Y, **kw):
    t = pd.concat(parts, ignore_index=True)
    return yield_summary(t, _logits(t, mass=mass), None, sizes, ycfg, Q, **kw)


def test_test_role_has_no_labels():
    test = _pairs("judgebench", "test", 10, pos_primacy=3)
    pool = _pairs("rb-chat", "pool", 100, pos_primacy=10)
    s = _summary([pool, test], {"rb-chat": 1000})
    assert set(s["test_quality"]) == TEST_KEYS
    masked = mask_test_labels(pd.concat([pool, test], ignore_index=True))
    t = masked[masked.role == "test"]
    for col in ("y1", "y2", "slot", "consistent", "c", "c_gold", "p", "d1", "d2", "abs_c"):
        assert t[col].isna().all(), col
    assert masked[masked.role == "pool"].y1.notna().all()
    assert masked[masked.role == "pool"].c.notna().all()
    assert masked.drop_reason.equals(pd.concat([pool, test], ignore_index=True).drop_reason)
    # the summary works on masked targets too
    s2 = yield_summary(masked, _logits(masked), None, {"rb-chat": 1000}, Y, Q)
    assert s2["projected_positives"] == s["projected_positives"]


def test_masking_hides_near_tie_drops_of_test_rows():
    test = _pairs("judgebench", "test", 10, drops=["near_tie"] * 3 + ["label_mass", "too_long"])
    pool = _pairs("rb-chat", "pool", 10, drops=["near_tie"])
    masked = mask_test_labels(pd.concat([pool, test], ignore_index=True))
    t = masked[masked.role == "test"]
    assert "near_tie" not in set(t.drop_reason.dropna())  # |c| < eps is label-derived
    assert list(t.drop_reason.dropna()) == ["label_mass", "too_long"]  # quality drops stay visible
    assert int(t.dropped.sum()) == 2
    assert (masked[masked.role == "pool"].drop_reason == "near_tie").sum() == 1


def test_report_on_a_yield_run_shows_no_judgebench_labels(tmp_path):
    import yaml
    from conftest import write_v2_run

    from positional_probe.config import config_to_dict, load_config
    from positional_probe.report import build_report

    root = tmp_path / "y"
    data = write_v2_run(root, n_pool=24, n_test=24)
    mask_test_labels(data["targets"]).to_parquet(root / "targets.parquet")
    cfg = load_config("configs/tiny_test.yaml", {"data.sample": "yield"})
    (root / "config.yaml").write_text(yaml.safe_dump(config_to_dict(cfg), sort_keys=False))
    text = build_report(root).read_text()
    labels = text.split("## 2. Labels and yield")[1].split("## 3.")[0]
    assert "judgebench" not in labels and "rb-chat" in labels
    data_sec = text.split("## 1. Data and drops")[1].split("## 2.")[0]
    jb = [l for l in data_sec.splitlines() if l.startswith("| judgebench")]
    assert jb and all("near_tie" not in l for l in jb)


def test_stop_on_low_projection():
    pool = _pairs("rb-chat", "pool", 100, pos_primacy=2)
    s = _summary([pool], {"rb-chat": 3000})
    assert s["projected_positives"] == 60
    assert "projected positives 60 < 150" in s["stop_reasons"]


def test_projection_sums_families_and_counts_dropped_in_denominator():
    a = _pairs("rb-chat", "pool", 100, pos_primacy=10, drops=["near_tie"] * 40)
    b = _pairs("mt-bench", "pool", 50, pos_recency=5)
    s = _summary([a, b], {"rb-chat": 1000, "mt-bench": 200})
    assert s["projected_positives"] == pytest.approx(100 + 20)
    assert s["projected_slot_min"] == pytest.approx(min(100, 20))
    assert s["per_source"]["rb-chat"]["positive_rate"] == pytest.approx(10 / 60)
    assert s["per_source"]["rb-chat"]["primacy_share"] == 1.0


def test_unknown_family_ignored_with_warning():
    a = _pairs("rb-chat", "pool", 100, pos_primacy=50)
    b = _pairs("other", "pool", 100, pos_primacy=50)
    s = _summary([a, b], {"rb-chat": 400})
    assert s["projected_positives"] == 200
    assert any("other" in w for w in s["warnings"])


def test_reserve_trigger():
    pool = _pairs("rb-chat", "pool", 100, pos_primacy=25, pos_recency=25)
    s = _summary([pool], {"rb-chat": 500})  # 250 projected
    assert s["projected_positives"] == 250 and not s["stop_reasons"] and s["reserve_triggered"]
    pool = _pairs("rb-chat", "pool", 100, pos_primacy=95, pos_recency=5)
    s = _summary([pool], {"rb-chat": 400}, slot_min=30)  # 400 projected, recency 20
    assert s["projected_positives"] == 400 and s["projected_slot_min"] == 20 and s["reserve_triggered"]
    pool = _pairs("rb-chat", "pool", 100, pos_primacy=50, pos_recency=50)
    s = _summary([pool], {"rb-chat": 400})
    assert not s["reserve_triggered"] and not s["stop_reasons"]


def test_stop_on_budget_breach():
    pool = _pairs("rb-chat", "pool", 100, pos_primacy=50)
    test = _pairs("judgebench", "test", 50, drops=["label_mass"] * 6 + ["near_tie"] * 4)
    s = _summary([pool, test], {"rb-chat": 1000})
    assert "judgebench drop rate 0.12 > 0.05 (label_mass)" in s["stop_reasons"]
    assert s["test_quality"]["quality_drop_rate"] == pytest.approx(0.12)  # near_tie is not a quality drop


def test_stop_on_label_mass():
    pool = _pairs("rb-chat", "pool", 100, pos_primacy=50)
    test = _pairs("judgebench", "test", 10)
    t = pd.concat([pool, test], ignore_index=True)
    lg = _logits(t)
    lg.loc[lg.item_id.str.startswith("judgebench"), "label_mass"] = 0.5
    s = yield_summary(t, lg, None, {"rb-chat": 1000}, Y, Q)
    assert any("judgebench" in r and "label mass" in r for r in s["stop_reasons"])
    assert not any(r.startswith("pool") for r in s["stop_reasons"])
    s = _summary([pool, test], {"rb-chat": 1000}, mass=0.5)
    assert sum("label mass" in r for r in s["stop_reasons"]) == 2


def test_per_source_metrics():
    pool = _pairs("rb-chat", "pool", 10, pos_primacy=2, pos_recency=2, drops=["tie"])
    t = pool.copy()
    lg = _logits(t, tokens=40, hit=True)
    s = yield_summary(t, lg, None, {"rb-chat": 10}, Y, Q)["per_source"]["rb-chat"]
    assert s["quality_drop_rate"] == 0.1 and s["mean_reasoning_tokens"] == 40 and s["hit_limit_rate"] == 1.0
    assert s["primacy_share"] == 0.5 and s["positive_rate"] == pytest.approx(4 / 9)
    assert s["pc"] == pytest.approx(5 / 9) and s["label_mass"] == pytest.approx(0.97)


def test_drop_rates_split_quality_and_too_long():
    pool = _pairs("rb-chat", "pool", 20, drops=["label_mass", "tie", "too_long", "too_long", "near_tie"])
    s = _summary([pool], {"rb-chat": 20})["per_source"]["rb-chat"]
    assert s["quality_drop_rate"] == pytest.approx(2 / 20)  # the budget quantity: label_mass + tie
    assert s["too_long_rate"] == pytest.approx(2 / 20)
    assert "drop_rate" not in s


def test_format_mix_and_written_agreement():
    pool = _pairs("rb-chat", "pool", 5)
    lg = _logits(pool)
    lg["stop_reason"] = ["final_verdict"] * 6 + ["limit"] * 3 + ["eos"]
    lg["written_verdict"] = ["Fox"] * 4 + [None] * 6
    lg["written_agrees"] = pd.array([True, True, True, False] + [pd.NA] * 6, dtype="boolean")
    too_long = pd.DataFrame([{"item_id": "rb-chat-0", "run": 1, "setting": "unsteered", "label_mass": None,
                              "reasoning_tokens": None, "hit_limit": None, "stop_reason": None,
                              "written_verdict": None, "written_agrees": pd.NA}])  # no generation: not counted
    s = yield_summary(pool, pd.concat([lg, too_long], ignore_index=True), None, {"rb-chat": 5}, Y, Q)
    m = s["per_source"]["rb-chat"]
    assert m["stop_final_verdict"] == pytest.approx(0.6) and m["stop_limit"] == pytest.approx(0.3)
    assert m["stop_eos"] == pytest.approx(0.1)
    assert m["written_verdict_share"] == pytest.approx(0.4) and m["written_agreement"] == pytest.approx(0.75)
    md = yield_markdown(s)
    for col in ("quality_drop_rate", "too_long_rate", "stop_final_verdict", "stop_limit", "stop_eos",
                "written_verdict_share", "written_agreement"):
        assert col in md, col
    assert "| rb-chat |" in md.split("## Format")[1]


# ---- CLI wiring with the GPU stages stubbed ----

def _stub(monkeypatch, pos_primacy, tmp_path):
    calls = []
    items = pd.concat([_pairs("rb-chat", "pool", 1000, start=0), _pairs("judgebench", "test", 40)])
    monkeypatch.setattr(cli, "load_items", lambda cfg: items)

    def gen(cfg, run, shard=None):
        calls.append(("generate", cfg.data.sample, cfg.name))
        run.mark_done("generate")

    def ext(cfg, run, shard=None):
        calls.append(("extract", cfg.data.sample, cfg.name))
        t = pd.concat([_pairs("rb-chat", "pool", 100, pos_primacy=pos_primacy), _pairs("judgebench", "test", 20)],
                      ignore_index=True)
        _logits(t).to_parquet(run.file("logits.parquet"))
        mask_test_labels(t).to_parquet(run.file("targets.parquet"))
        t[["item_id"]].to_parquet(run.file("items.parquet"))
        run.mark_done("extract")

    monkeypatch.setattr(cli, "run_generate", gen)
    monkeypatch.setattr(cli, "run_extract", ext)
    return calls


def test_cli_exit_2_on_stop(monkeypatch, tmp_path, capsys):
    calls = _stub(monkeypatch, pos_primacy=2, tmp_path=tmp_path)  # 2/100 * 1000 = 20 projected
    rc = cli.main(["yield-check", "configs/tiny_test.yaml", "--output-dir", str(tmp_path)])
    assert rc == 2
    out = capsys.readouterr().out
    assert "projected positives 20 < 150" in out
    d = tmp_path / "tiny_test-yield"
    assert [c[0] for c in calls] == ["generate", "extract"] and calls[0][1:] == ("yield", "tiny_test-yield")
    data = json.loads((d / "yield.json").read_text())
    assert data["projected_positives"] == 20 and (d / "yield.md").exists()
    assert str(d / "yield.json") in out or str(d) in out


def test_cli_exit_0_and_skips_done_stages(monkeypatch, tmp_path):
    calls = _stub(monkeypatch, pos_primacy=40, tmp_path=tmp_path)  # 400 projected
    assert cli.main(["yield-check", "configs/tiny_test.yaml", "--output-dir", str(tmp_path)]) == 0
    assert cli.main(["yield-check", "configs/tiny_test.yaml", "--output-dir", str(tmp_path)]) == 0
    assert len(calls) == 2  # second invocation skipped both stages
    md = (tmp_path / "tiny_test-yield" / "yield.md").read_text()
    assert "rb-chat" in md and "JudgeBench" in md


def test_cli_uses_vllm_and_shards(monkeypatch, tmp_path):
    calls = _stub(monkeypatch, pos_primacy=40, tmp_path=tmp_path)
    seen = []
    monkeypatch.setattr(cli, "generate_vllm", lambda cfg, run, gpus, path, ov, force=False: (
        seen.append(("vllm", gpus, ov)), run.mark_done("generate")))
    monkeypatch.setattr(cli, "run_sharded", lambda name, cfg, run, gpus, path, ov, force=False: (
        seen.append((name, gpus, ov)), calls.append(("extract", None, None)) or _finish_extract(monkeypatch, cfg, run)))
    cli.main(["yield-check", "configs/tiny_test.yaml", "--output-dir", str(tmp_path), "--engine", "vllm", "--gpus", "2"])
    assert seen[0][:2] == ("vllm", 2) and seen[1][:2] == ("extract", 2)
    assert seen[1][2]["data.sample"] == "yield" and seen[1][2]["name"] == "tiny_test-yield"


def _finish_extract(monkeypatch, cfg, run):
    cli.run_extract(cfg, run)
