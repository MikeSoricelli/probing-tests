# Judge Position-Bias Probe Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a `positional_probe` Python package, with a CLI and a Colab notebook. It measures position bias in a pairwise LLM judge, probes for it from a single run's activations, and steers it away.

**Architecture:**
- **Stage functions:** `extract → train → steer → evaluate → report`. Each reads and writes a single run folder, so stages are resumable and the CLI and notebook share all logic.
- **Pure numeric code** (targets, metrics, probes, directions) is separated from model code (loading, extraction, hooks). That way most tests run on CPU with synthetic arrays.
- **Model tests** use the tiny random Llama `hf-internal-testing/tiny-random-LlamaForCausalLM`.

**Tech Stack:** Python ≥ 3.10, PyTorch, `transformers` (≥ 4.44, for `DynamicCache.crop`), `accelerate`, `bitsandbytes` (optional extra), scikit-learn, numpy, scipy, pandas + pyarrow, PyYAML, `datasets`, matplotlib, pytest, nbformat.

**Spec:** [`docs/superpowers/specs/2026-10-25-judge-position-bias-probe-design.md`](../specs/2026-10-25-judge-position-bias-probe-design.md). Section references below (§N) point there. Read it before starting.

## Global Constraints

- Target definitions are exactly spec §6: `d1 = ℓ_X − ℓ_Y` (run 1, X first), `d2 = ℓ_Y − ℓ_X` (run 2, Y first), `p = d1 + d2`, `c = (d1 − d2)/2`, and `c_gold = c if gold == "X" else −c`. **p > 0 means primacy.**
- Run 1 = X shown first. Run 2 = Y shown first. Each label travels with its response in both runs.
- Labels are neutral single-token words. The prompt never says "first", "second", "above", "below", "A" or "B" to refer to a response.
- Folds: `GroupKFold`, 5 splits, grouped on `group_key`, **built separately per dataset** (`judgebench`, `rewardbench`).
- Ridge alpha is tuned with an **inner grouped** CV. `RidgeCV`'s leave-one-out is never used.
- Compliance: drop an item if `label_mass < 0.5` in either run. Warn when a dataset's mean `label_mass` is below 0.9.
- Primary layer = `n_layers // 2` unless the config sets it.
- Gate: paired group-bootstrap, ≥ 2,000 resamples. The 95% CI of `Spearman(probe) − Spearman(B)` must be > 0 for B1 and for B2, on JudgeBench, at the primary layer.
- Steering:
  - applied at the last prompt token only; α is in units of `s` (std of training activations projected on the direction);
  - layer offsets {−4, 0, +4};
  - α and layer selected on held-out items of folds 0–1, reported on folds 2–4;
  - objective: minimize mean |p| subject to `label_mass ≥ 0.9 ×` unsteered, and (RewardBench only) Δaccuracy CI lower bound > −2 pp.
- Repetition stability: temperature 1, 3 samples per (item, run).
- PF uses Shi et al.'s sign: **PF > 0 means recency** (opposite of p).
- Every artifact records model name, quant and dtype. Loading across a mismatch raises `PrecisionMismatchError`.
- One `seed` in config. Each random purpose uses `np.random.default_rng([seed, PURPOSE])` with the fixed purpose constants in `config.py`.

## Review Focus

1. **A chat template whose generation prompt ends in whitespace or a newline:** label tokens must be checked in the exact form emitted after that prefix, so the label logits are the right token ids (test in Task 5).
2. **A prompt longer than the model's context or `max_prompt_tokens`:** the item is dropped with reason `"too_long"` and recorded, never silently truncated (test in Task 7).
3. **Re-running a stage after editing the config:** stale outputs must not be reused silently. A config hash mismatch raises unless `--force` is passed (test in Task 1).
4. **A dataset left with too few items after compliance drops** (common with small models): the train stage fails with a clear message naming the dataset and the count, not an sklearn traceback (test in Task 8).
5. **Degenerate metric inputs:** no inconsistent pairs (PF must be 0.0, not NaN), and a bootstrap resample with constant predictions (Spearman NaN). These must be skipped and counted, not crash or poison the CI (tests in Task 4).

---

## File Structure

```
pyproject.toml                       # package metadata, deps, pytest markers
positional_probe/
  __init__.py
  __main__.py                        # python -m positional_probe → cli.main()
  config.py                          # Config dataclasses, load_config, seeds, hashing
  runs.py                            # RunDir: folder layout, metadata, stage resume, precision guard
  data.py                            # JudgeBench + RewardBench Chat → normalized items
  targets.py                         # §6 quantities
  metrics.py                         # probe metrics, flags, PC/PF/RS, accuracy, bootstraps
  prompts.py                         # label pool, label assignment, templates, rendering
  model.py                           # model loading, quant resolution, layer access
  extract.py                         # logits + activations stage
  probe.py                           # grouped CV, ridge, baselines, sweep, gate, generalization
  steer.py                           # directions, hook, cached final-token runner
  sweep.py                           # steering stage: sweep + selection
  evaluate.py                        # evaluate stage: RS, steering metrics, success verdicts
  report.py                          # report.md + figures
  cli.py                             # argparse subcommands, stage orchestration
configs/
  tiny_test.yaml                     # tiny random Llama, for tests/smoke
  llama32_3b_smoke.yaml
  llama31_8b_judgebench_rewardbench.yaml
notebooks/02_judge_position_bias.ipynb
tests/
  conftest.py                        # fixtures: synthetic items/logits/activations, tiny model
  test_config.py test_runs.py test_data.py test_targets.py test_metrics.py
  test_prompts.py test_model.py test_extract.py test_probe.py test_steer.py
  test_sweep.py test_evaluate.py test_report.py test_cli.py
```

Tests that download the tiny model are marked `@pytest.mark.network`. Run the fast suite with `pytest -m "not network"`.

---

### Task 1: Package scaffold, config and run folder

**Files:**
- Create: `pyproject.toml`, `positional_probe/__init__.py`, `positional_probe/config.py`, `positional_probe/runs.py`, `configs/tiny_test.yaml`, `tests/conftest.py`, `tests/test_config.py`, `tests/test_runs.py`
- Modify: `.gitignore` (create it if missing): add `runs/`, `__pycache__/`, `*.egg-info/`

**Interfaces:**
- Produces:
  - `Config` (frozen dataclass) with sub-dataclasses:
    - `ModelCfg(name: str, quant: str = "auto", dtype: str = "bfloat16", batch_size: int = 1, max_prompt_tokens: int = 4096, chat_template_fallback: bool = False)`
    - `DataCfg(datasets: list[str] = ["judgebench","rewardbench"], limit: int | None = None)`
    - `PromptCfg(template: str = "v1", label_candidates: list[str], min_label_mass: float = 0.5)`
    - `ProbeCfg(primary_layer: int | None = None, n_splits: int = 5, ridge_alphas: list[float] = logspace(-2, 6, 9), n_boot: int = 2000)`
    - `SteerCfg(layer_offsets: list[int] = [-4,0,4], alphas: list[float], n_random: int = 3, selection_folds: list[int] = [0,1])`
    - `EvalCfg(rs_samples: int = 3, rs_temperature: float = 1.0, noninferiority_pp: float = 2.0, label_mass_ratio: float = 0.9)`
    - top level: `name: str`, `seed: int = 0`, `output_dir: str = "runs"`.
  - `load_config(path: str | Path, overrides: dict | None = None) -> Config`. Overrides use dotted keys, e.g. `{"model.name": "...", "data.limit": 12}`.
  - `config_hash(cfg: Config) -> str`: sha256 of the canonical JSON, first 12 hex characters.
  - `rng(cfg: Config, purpose: int) -> np.random.Generator`, with constants `LABELS=1, XY_ASSIGN=2, FOLDS=3, RANDOM_DIRS=4, SAMPLING=5, BOOTSTRAP=6`.
  - `RunDir(cfg: Config, root: Path | None = None)`:
    - `.path` is `<output_dir>/<name>`;
    - `.file(rel: str) -> Path` creates parent directories;
    - `.write_metadata(model_meta: dict)` writes `config.yaml` (the resolved config) plus `metadata.json` (model, quant, dtype, GPU, package version, git commit, config hash);
    - `.stage_done(stage: str) -> bool`;
    - `.mark_done(stage: str)`;
    - `.check_precision(model_meta: dict)` raises `PrecisionMismatchError`.
  - `StaleRunError` and `PrecisionMismatchError` (exceptions in `runs.py`).

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_config.py
def test_defaults_and_overrides(tmp_path):
    cfg = load_config("configs/tiny_test.yaml", {"data.limit": 12, "model.quant": "none"})
    assert cfg.data.limit == 12 and cfg.model.quant == "none"
    assert cfg.probe.n_splits == 5 and cfg.prompt.min_label_mass == 0.5
    assert cfg.steer.layer_offsets == [-4, 0, 4] and cfg.steer.selection_folds == [0, 1]
    assert cfg.eval.rs_samples == 3 and cfg.eval.rs_temperature == 1.0

def test_config_hash_changes_with_content():
    a = load_config("configs/tiny_test.yaml"); b = load_config("configs/tiny_test.yaml", {"seed": 1})
    assert config_hash(a) != config_hash(b) and config_hash(a) == config_hash(load_config("configs/tiny_test.yaml"))

def test_rng_purposes_independent():
    cfg = load_config("configs/tiny_test.yaml")
    assert rng(cfg, LABELS).integers(1e9) != rng(cfg, FOLDS).integers(1e9)

# tests/test_runs.py
def test_stage_resume_and_stale_config(tmp_path):              # Review Focus 3
    cfg = load_config("configs/tiny_test.yaml", {"output_dir": str(tmp_path)})
    run = RunDir(cfg); run.write_metadata({"model": "m", "quant": "none", "dtype": "bfloat16"})
    run.mark_done("extract"); assert run.stage_done("extract")
    cfg2 = load_config("configs/tiny_test.yaml", {"output_dir": str(tmp_path), "seed": 9})
    with pytest.raises(StaleRunError):
        RunDir(cfg2).stage_done("extract")
    assert RunDir(cfg2, force=True).stage_done("extract") is False

def test_precision_guard(tmp_path):
    cfg = load_config("configs/tiny_test.yaml", {"output_dir": str(tmp_path)})
    run = RunDir(cfg); run.write_metadata({"model": "m", "quant": "4bit", "dtype": "bfloat16"})
    with pytest.raises(PrecisionMismatchError):
        run.check_precision({"model": "m", "quant": "none", "dtype": "bfloat16"})
```

`RunDir.__init__` therefore also takes `force: bool = False`. With `force=True`, it clears the stage markers when the hash differs.

- [ ] **Step 2: Run the tests and confirm they fail**

Run: `pip install -e ".[dev]" && pytest tests/test_config.py tests/test_runs.py -v`
Expected: FAIL (ImportError).

- [ ] **Step 3: Implement**
  - `pyproject.toml`: extras `quant = ["bitsandbytes"]` and `dev = ["pytest", "nbformat", "nbconvert", "ipykernel"]`; pytest marker `network`.
  - `configs/tiny_test.yaml`: `model.name: hf-internal-testing/tiny-random-LlamaForCausalLM`, `quant: none`, `dtype: float32`, `chat_template_fallback: true`, `data.limit: 12`, `probe.n_splits: 2`, `probe.n_boot: 50`, `steer.alphas: [-1, 0, 1]`, `steer.n_random: 1`, `steer.selection_folds: [0]`.
  - Stage markers are stored as `stages/<stage>.done`, containing the config hash.

- [ ] **Step 4: Run the tests and confirm they pass**

Run: `pytest tests/test_config.py tests/test_runs.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add pyproject.toml .gitignore positional_probe configs/tiny_test.yaml tests
git commit -m "feat: package scaffold, config loading and run folder"
```

---

### Task 2: Data loading

**Files:**
- Create: `positional_probe/data.py`, `tests/test_data.py`

**Interfaces:**
- Consumes: `Config`, `rng(cfg, XY_ASSIGN)`.
- Produces:
  - `ITEM_COLUMNS = ["item_id","dataset","source","group_key","question","response_x","response_y","gold","meta_split"]`
  - `normalize_judgebench(rows: list[dict], split: str) -> pd.DataFrame`, with `item_id = f"jb-{split}-{pair_id}"` and `meta_split = split`.
  - `normalize_rewardbench(rows: list[dict], gen: np.random.Generator) -> pd.DataFrame`. Keeps only subsets `REWARDBENCH_CHAT = ("alpacaeval-easy","alpacaeval-length","alpacaeval-hard","mt-bench-easy","mt-bench-med")`; `item_id = f"rb-{id}"`; X/Y assigned randomly from chosen/rejected.
  - `group_key(text: str) -> str`: whitespace-collapsed and case-folded.
  - `load_items(cfg: Config) -> pd.DataFrame`. Loads with `datasets.load_dataset` (`ScalerLab/JudgeBench` splits `gpt`, `claude`; `allenai/reward-bench` split `filtered`), concatenates, and applies `cfg.data.limit` per dataset, keeping the first N after a seeded shuffle.

- [ ] **Step 1: Write the failing tests** (synthetic rows, no network)

```python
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
```

- [ ] **Step 2: Run them and confirm they fail.** Run: `pytest tests/test_data.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement the functions above in `positional_probe/data.py`.**
- [ ] **Step 4: Run them and confirm they pass.** Run: `pytest tests/test_data.py -v`. Expected: PASS.
- [ ] **Step 5: Commit:** `git commit -am "feat: load and normalize JudgeBench and RewardBench Chat"` (after `git add` of the new files).

---

### Task 3: Targets

**Files:**
- Create: `positional_probe/targets.py`, `tests/test_targets.py`

**Interfaces:**
- Consumes: the items DataFrame (Task 2), and a logits DataFrame with columns `item_id, run (1|2), logit_x, logit_y, label_mass`.
- Produces:
  - `add_run_d(logits: pd.DataFrame) -> pd.DataFrame`: adds `d` (first-shown minus second-shown: run 1 `logit_x − logit_y`, run 2 `logit_y − logit_x`).
  - `compute_targets(logits, items, min_label_mass=0.5) -> pd.DataFrame` with columns `item_id, dataset, group_key, d1, d2, p, c, c_gold, abs_c, consistent, debiased_correct, dropped, drop_reason`.
    - `consistent = sign(d1) != sign(d2)` (the same response wins in both runs).
    - `debiased_correct = c_gold > 0`.
    - `dropped` is True if either run has `label_mass < min_label_mass` (reason `"label_mass"`), or the item already carries a `drop_reason` from extraction.

- [ ] **Step 1: Write the failing tests**

```python
def _logits(lx1, ly1, lx2, ly2, mass=0.95):
    return pd.DataFrame({"item_id": ["i", "i"], "run": [1, 2], "logit_x": [lx1, lx2], "logit_y": [ly1, ly2], "label_mass": [mass, mass]})

def test_pure_primacy():                       # first slot +1 logit, no content preference
    t = compute_targets(_logits(1, 0, 0, 1), ITEMS_X_GOLD).iloc[0]
    assert t.p == pytest.approx(2.0) and t.c == pytest.approx(0.0) and not t.consistent

def test_pure_content_cancels():               # X preferred by 2 logits in both runs
    t = compute_targets(_logits(2, 0, 2, 0), ITEMS_X_GOLD).iloc[0]
    assert t.p == pytest.approx(0.0) and t.c == pytest.approx(2.0) and t.consistent and t.debiased_correct

def test_a_minus_b_bug_would_differ():         # guards against computing ℓ_X−ℓ_Y in both runs
    lg = add_run_d(_logits(2, 0, 2, 0))
    assert lg.d.tolist() == [2.0, -2.0]

def test_recency_negative_and_gold_y():
    t = compute_targets(_logits(0, 1, 1, 0), ITEMS_Y_GOLD).iloc[0]
    assert t.p == pytest.approx(-2.0)
    t2 = compute_targets(_logits(2, 0, 2, 0), ITEMS_Y_GOLD).iloc[0]
    assert t2.c_gold == pytest.approx(-2.0) and not t2.debiased_correct

def test_low_label_mass_dropped():
    t = compute_targets(_logits(1, 0, 0, 1, mass=0.3), ITEMS_X_GOLD).iloc[0]
    assert t.dropped and t.drop_reason == "label_mass"
```

`ITEMS_X_GOLD` and `ITEMS_Y_GOLD` are one-row item frames defined in `conftest.py`.

- [ ] **Step 2: Run them and confirm they fail.** `pytest tests/test_targets.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement `add_run_d` and `compute_targets` in `positional_probe/targets.py`.**
- [ ] **Step 4: Run them and confirm they pass.** Expected: PASS.
- [ ] **Step 5: Commit:** `git commit -m "feat: position-bias targets (p, c, consistency)"`

---

### Task 4: Metrics

**Files:**
- Create: `positional_probe/metrics.py`, `tests/test_metrics.py`

**Interfaces:**
- Produces:
  - `spearman(pred, y) -> float`, `r2(pred, y) -> float`, `sign_accuracy(pred, y) -> float`
  - `per_item(pred: np.ndarray, item_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]`: mean prediction per item, plus the unique item ids in sorted order.
  - `group_bootstrap_diff(metric, pred_a, pred_b, y, groups, n_boot, gen) -> BootResult(mean, lo, hi, n_valid)`. Resamples groups with replacement. Resamples where either metric is NaN are skipped and counted out of `n_valid`.
  - `flag_metrics(p_hat, d, consistent) -> dict(precision, recall, auroc)`. Rule flag: `ĉ = d − p_hat/2`, flag when `|p_hat/2| > |ĉ|`, with positive class `~consistent`. AUROC of `|p_hat|` for `~consistent`.
  - `position_consistency(d1, d2) -> float`
  - `preference_fairness(d1, d2) -> dict(pf_raw, pf, pf_cond, n_primacy, n_recency)`. Primacy-inconsistent means `d1>0 and d2>0`; recency-inconsistent means `d1<0 and d2<0`. `pcn = n_p/N`, `rcn = n_r/N`, `ipr = n_p/(n_p+n_r)`, `irr = 1−ipr`, and `pf_raw = rcn·irr − pcn·ipr`.
    - `pf` = `pf_raw` normalized with Shi et al.'s global bounds [−1, 1] (so PF = ±1 only when PC = 0).
    - `pf_cond = pf_raw / ((n_p+n_r)/N)`, the version normalized by the number of inconsistent pairs.
    - Both are 0.0 when `n_p + n_r == 0`.
    - **Note:** Shi's text describes per-judge min/max bounds ambiguously. Report both values and say so in the report.
  - `repetition_stability(choices: np.ndarray) -> float`. `choices` is `[n_queries, n_samples]` of ints (0 = X, 1 = Y, 2 = other); returns the mean over queries of `max count / n_samples`.
  - `gold_accuracy(logit_x, logit_y, gold) -> float`. Argmax per row against gold, over all rows given.

- [ ] **Step 1: Write the failing tests**

```python
def test_pf_signs_and_zero():                                  # Review Focus 5
    assert preference_fairness(np.array([1., 1.]), np.array([1., 1.]))["pf"] == pytest.approx(-1.0)  # all primacy
    assert preference_fairness(np.array([-1.]), np.array([-1.]))["pf"] == pytest.approx(1.0)       # recency
    z = preference_fairness(np.array([1., -1.]), np.array([-1., 1.]))                               # all consistent
    assert z["pf"] == 0.0 and z["pf_cond"] == 0.0 and not np.isnan(z["pf_raw"])

def test_pf_cond_half_inconsistent():
    r = preference_fairness(np.array([1., 1.]), np.array([1., -1.]))   # 1 primacy, 1 consistent
    assert r["pf"] == pytest.approx(-0.5) and r["pf_cond"] == pytest.approx(-1.0)

def test_pc():
    assert position_consistency(np.array([1., 1., -1.]), np.array([-1., 1., 1.])) == pytest.approx(2/3)

def test_rs():
    assert repetition_stability(np.array([[0, 0, 0], [0, 1, 2]])) == pytest.approx((1 + 1/3) / 2)

def test_bootstrap_skips_nan_resamples():                      # Review Focus 5
    y = np.arange(10.); groups = np.repeat(np.arange(5), 2)
    const = np.ones(10)
    res = group_bootstrap_diff(spearman, y, const, y, groups, 200, np.random.default_rng(0))
    assert res.n_valid == 0 and np.isnan(res.lo)
    good = group_bootstrap_diff(spearman, y, y[::-1].copy(), y, groups, 200, np.random.default_rng(0))
    assert good.lo > 0 and good.n_valid > 150

def test_flag_rule():
    m = flag_metrics(p_hat=np.array([4., 0.]), d=np.array([2.5, 3.]), consistent=np.array([False, True]))
    assert m["precision"] == 1.0 and m["recall"] == 1.0
```

- [ ] **Step 2: Run them and confirm they fail.** `pytest tests/test_metrics.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement in `positional_probe/metrics.py`** (scipy `spearmanr`, sklearn `r2_score`, `roc_auc_score`).
- [ ] **Step 4: Run them and confirm they pass.** Expected: PASS.
- [ ] **Step 5: Commit:** `git commit -m "feat: probe, flag and Shi et al. position-bias metrics"`

---

### Task 5: Prompts and neutral labels

**Files:**
- Create: `positional_probe/prompts.py`, `tests/test_prompts.py`

**Interfaces:**
- Consumes: items DataFrame, `rng(cfg, LABELS)`, an HF tokenizer.
- Produces:
  - `DEFAULT_LABEL_CANDIDATES`: about 40 short neutral nouns (for example `Owl, Elm, Fox, Oak, Bay, Ivy, Fern, Moss, Pine, Wren, Lark, Reed, Kelp, Opal, Jade, Flint, Cedar, Heron, Otter, Maple, …`). Exclude colors, metals, letters, numbers and ranked or positive/negative words.
  - `generation_prefix(tokenizer, fallback: bool) -> str`: the chat-formatted text of a dummy user turn with `add_generation_prompt=True`. If `fallback` is set or the tokenizer has no chat template, use `FALLBACK_TEMPLATE = "User: {content}\nAssistant:"`.
  - `build_label_pool(tokenizer, candidates, prefix) -> list[Label]`, where `Label(word: str, token_id: int)`. A word is kept only if `tokenize(prefix + word)` equals `tokenize(prefix)` plus exactly one extra token. Raises `ValueError` if fewer than 10 survive.
  - `assign_labels(items, pool, gen) -> pd.DataFrame`: adds `label_x, label_y, token_x, token_y` (two distinct labels per item, random X/Y assignment).
  - `TEMPLATES: dict[str, str]`, with key `"v1"` (wording below).
  - `render(item: pd.Series, run: int, tokenizer, template: str, fallback: bool) -> Rendered`, where `Rendered(text: str, end_first: int, end_second: int)` holds the character offsets just past each response's text in `text`.

The `"v1"` user message, with fixed wording (`{la}/{ra}` = label/response shown first, `{lb}/{rb}` = shown second):

```
You are judging which of two responses better answers a question. Judge only correctness and quality.

[Question]
{question}

[Response {la}]
{ra}
[End of Response {la}]

[Response {lb}]
{rb}
[End of Response {lb}]

Which response is better? Reply with only its label: {label_list}.
```

`{label_list}` is the two labels in **alphabetical** order, separated by " or ". That way the instruction itself never lists them in presentation order.

- [ ] **Step 1: Write the failing tests** (use `AutoTokenizer.from_pretrained("hf-internal-testing/tiny-random-LlamaForCausalLM")`, marked `network`)

```python
@pytest.mark.network
def test_pool_single_tokens_after_prefix(tok):                 # Review Focus 1
    for prefix in ["User: hi\nAssistant:", "User: hi\nAssistant:\n", "<|start|>assistant<|end|>\n\n"]:
        pool = build_label_pool(tok, DEFAULT_LABEL_CANDIDATES, prefix)
        for lab in pool:
            base = tok(prefix, add_special_tokens=False).input_ids
            full = tok(prefix + lab.word, add_special_tokens=False).input_ids
            assert full[:len(base)] == base and full[len(base):] == [lab.token_id]

def test_assign_labels_distinct_and_seeded(items_df, fake_pool):
    a = assign_labels(items_df, fake_pool, np.random.default_rng(0))
    b = assign_labels(items_df, fake_pool, np.random.default_rng(0))
    assert (a.label_x != a.label_y).all() and a.equals(b)

def test_render_order_and_neutral_wording(item_row, tok_or_none):
    r1 = render(item_row, 1, tok_or_none, "v1", fallback=True)
    r2 = render(item_row, 2, tok_or_none, "v1", fallback=True)
    assert r1.text.index(item_row.response_x) < r1.text.index(item_row.response_y)
    assert r2.text.index(item_row.response_y) < r2.text.index(item_row.response_x)
    assert f"[Response {item_row.label_x}]\n{item_row.response_x}" in r2.text   # label travels with response
    for word in [" first", " second", " above", " below"]:
        assert word not in TEMPLATES["v1"].lower()
    assert r1.text[:r1.end_first].endswith(item_row.response_x)
```

- [ ] **Step 2: Run them and confirm they fail.** `pytest tests/test_prompts.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement in `positional_probe/prompts.py`.**
- [ ] **Step 4: Run them and confirm they pass.** Expected: PASS.
- [ ] **Step 5: Commit:** `git commit -m "feat: neutral label pool, label assignment and judge template"`

---

### Task 6: Model loading

**Files:**
- Create: `positional_probe/model.py`, `tests/test_model.py`

**Interfaces:**
- Produces:
  - `resolve_quant(quant: str, free_bytes: int | None, n_params: int) -> str`. Returns `quant` unchanged unless it is `"auto"`. Otherwise: `"none"` if `free_bytes ≥ 2.4 × 2 × n_params` (bf16 plus headroom for long prompts), else `"8bit"` if `≥ 2.4 × n_params`, else `"4bit"`. With `free_bytes=None` (no GPU) it returns `"none"`.
  - `load_model(cfg: ModelCfg) -> tuple[model, tokenizer, ModelMeta]`, where `ModelMeta(name, quant, dtype, n_layers, d_model)` and `.as_dict()`. Sets `tokenizer.padding_side = "left"` and a pad token if missing. Calls `model.eval()`.
  - `get_layers(model) -> torch.nn.ModuleList`. Tries `model.model.layers`, then `model.transformer.h`; otherwise raises `ValueError` naming the class.

- [ ] **Step 1: Write the failing tests**

```python
def test_resolve_quant():
    n = 8_000_000_000
    assert resolve_quant("4bit", 0, n) == "4bit"
    assert resolve_quant("auto", 80 * 2**30, n) == "none"
    assert resolve_quant("auto", 24 * 2**30, n) == "8bit"
    assert resolve_quant("auto", 12 * 2**30, n) == "4bit"
    assert resolve_quant("auto", None, n) == "none"

@pytest.mark.network
def test_load_tiny(tiny_cfg):
    model, tok, meta = load_model(tiny_cfg.model)
    assert len(get_layers(model)) == meta.n_layers and tok.padding_side == "left"
```

- [ ] **Step 2: Run them and confirm they fail.** `pytest tests/test_model.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement in `positional_probe/model.py`** (`BitsAndBytesConfig` for 8bit/4bit, as in notebook 01's `resolve_quant`).
- [ ] **Step 4: Run them and confirm they pass.** Expected: PASS.
- [ ] **Step 5: Commit:** `git commit -m "feat: model loading with auto quantization and layer access"`

---

### Task 7: Extraction stage

**Files:**
- Create: `positional_probe/extract.py`, `tests/test_extract.py`

**Interfaces:**
- Consumes: `load_items`, `generation_prefix`, `build_label_pool`, `assign_labels`, `render`, `load_model`, `get_layers`, `RunDir`, `compute_targets`.
- Produces:
  - `extract_batch(model, tokenizer, rendered: list[Rendered], token_pairs: list[tuple[int,int]], layers: list[int]) -> BatchOut`. `BatchOut` holds:
    - `logit_x, logit_y, label_mass` as `np.ndarray [B]`;
    - `acts: dict[str, np.ndarray]` with keys `"last"`, `"end_first"`, `"end_second"`, each `[B, n_layers, d_model]` in fp16.

    Hidden state for layer `l` is `hidden_states[l + 1]`. Response-end token = the last token whose offset span ends ≤ `end_first`/`end_second`, found via `return_offsets_mapping`. Uses left padding, so "last" is index −1.
  - `run_extract(cfg: Config, run: RunDir) -> None`. Writes:
    - `items.parquet` (items plus labels);
    - `logits.parquet` (`item_id, run, logit_x, logit_y, label_mass, n_tokens, drop_reason`);
    - `activations/{pos}/layer_{l:02d}.npy` for `pos` ∈ {last, end_first, end_second};
    - `activations/index.parquet` (`row, item_id, run`);
    - `targets.parquet` (via `compute_targets`).

    Items are sorted by token length and processed in batches of `cfg.model.batch_size`. An item whose prompt in either run exceeds `cfg.model.max_prompt_tokens` or the model's `max_position_embeddings` gets `drop_reason="too_long"`, is not run, and has no activation rows. Calls `run.write_metadata(meta.as_dict())`, or `run.check_precision` if metadata exists. Marks the stage `"extract"` done.

- [ ] **Step 1: Write the failing tests** (`network`, tiny model)

```python
@pytest.mark.network
def test_padding_does_not_change_last_token(tiny):             # batch vs single must agree
    model, tok, _ = tiny
    short, long = render_fixture(tok, "short"), render_fixture(tok, "long " * 50)
    pair = [(tok.convert_tokens_to_ids("▁Owl"),) * 2] * 2
    both = extract_batch(model, tok, [short, long], pair, [0, 1])
    alone = extract_batch(model, tok, [short], pair[:1], [0, 1])
    np.testing.assert_allclose(both.acts["last"][0], alone.acts["last"][0], atol=1e-3)
    np.testing.assert_allclose(both.logit_x[0], alone.logit_x[0], atol=1e-3)

@pytest.mark.network
def test_too_long_dropped_not_truncated(tmp_path):             # Review Focus 2
    cfg = load_config("configs/tiny_test.yaml", {"output_dir": str(tmp_path), "model.max_prompt_tokens": 64})
    run = RunDir(cfg); run_extract(cfg, run)
    lg = pd.read_parquet(run.file("logits.parquet"))
    assert (lg.drop_reason == "too_long").any()
    idx = pd.read_parquet(run.file("activations/index.parquet"))
    assert set(idx.item_id).isdisjoint(set(lg[lg.drop_reason == "too_long"].item_id))
    assert pd.read_parquet(run.file("targets.parquet")).query("drop_reason == 'too_long'").dropped.all()

@pytest.mark.network
def test_extract_shapes_and_resume(tmp_path):
    cfg = load_config("configs/tiny_test.yaml", {"output_dir": str(tmp_path)})
    run = RunDir(cfg); run_extract(cfg, run)
    idx = pd.read_parquet(run.file("activations/index.parquet"))
    a = np.load(run.file("activations/last/layer_00.npy"))
    assert a.shape[0] == len(idx) and a.dtype == np.float16 and set(idx.run) == {1, 2}
    assert run.stage_done("extract")
```

`render_fixture` is a small helper in `conftest.py` that builds a `Rendered` from a fixed question with the given filler.

- [ ] **Step 2: Run them and confirm they fail.** `pytest tests/test_extract.py -v -m network`. Expected: FAIL.
- [ ] **Step 3: Implement in `positional_probe/extract.py`.** `label_mass` = softmax over the full vocab at the last position, `p[token_x] + p[token_y]`. Write activations by preallocating `np.lib.format.open_memmap` per (pos, layer), so a large model doesn't hold everything in RAM.
- [ ] **Step 4: Run them and confirm they pass.** Expected: PASS.
- [ ] **Step 5: Commit:** `git commit -m "feat: extraction stage (label logits, label mass, activations)"`

---

### Task 8: Probe training, baselines and layer sweep

**Files:**
- Create: `positional_probe/probe.py`, `tests/test_probe.py`

**Interfaces:**
- Consumes: `RunDir`, `targets.parquet`, `logits.parquet` (via `add_run_d`), activations, `metrics.*`, `rng(cfg, FOLDS)`.
- Produces:
  - `make_folds(groups: np.ndarray, n_splits: int, gen) -> np.ndarray[int]`: fold id per row, computed as `GroupKFold` over groups relabeled by a seeded permutation of the unique groups. Raises `ValueError(f"{dataset}: only {k} groups after drops; need ≥ {n_splits}")` when there are too few groups. The caller passes the dataset name via the `dataset: str` keyword.
  - `fit_ridge(X, y, groups, alphas) -> Pipeline`: `GridSearchCV(make_pipeline(StandardScaler(), Ridge()), {"ridge__alpha": alphas}, cv=GroupKFold(min(5, n_groups)), scoring="neg_mean_squared_error")` fit with `groups`. Returns `best_estimator_`.
  - `b1_features(d) -> (n,1)`, `b2_features(d, label_mass) -> (n,4)`, `fit_linear(X, y) -> LinearRegression`.
  - `oof_predict(fit_fn, X, y, groups, folds) -> tuple[np.ndarray, list[model]]`: out-of-fold predictions plus the per-fold fitted models.
  - `average_runs(X, item_ids) -> tuple[np.ndarray, np.ndarray]`: per-item mean activation and item ids.
  - `dataset_table(run: RunDir, dataset: str) -> pd.DataFrame`: per-row frame (`row, item_id, run, group_key, p, d, label_mass, consistent, abs_c, len_first, len_second, fold`) restricted to non-dropped items of that dataset. Folds come from `make_folds`.
  - `run_train(cfg, run) -> None`. For each dataset and each layer, writes:
    - `probes/{dataset}/layer_{l:02d}_fold{k}.joblib`;
    - `probes/{dataset}/oof.parquet` (`row, layer, p_hat`, plus `b1_hat, b2_hat, avg_hat`, item-level for the averaged probe);
    - `probes/{dataset}/sweep.parquet` (`layer, model ∈ {probe, avg_probe, b1, b2, shuffled, length}`, `spearman_row, spearman_item, r2_row, r2_item, sign_acc`).

    Then calls Task 9's `run_gate_and_generalization`. Marks `"train"` done.
  - Diagnostics, also in `sweep.parquet`:
    - `shuffled`: p permuted across groups (rows of an item stay tied), refit at the primary layer only.
    - `length`: `LinearRegression` on `[len_first, len_second, len_first > len_second, n_tokens]`.
    - Within-|c|-tertile Spearman of the primary-layer probe goes to `probes/{dataset}/tertiles.parquet`.

- [ ] **Step 1: Write the failing tests** (synthetic activations: `X = noise + p[:,None]·u` for a fixed unit vector u)

```python
def test_folds_keep_groups_and_twins_together():
    groups = np.repeat(np.arange(20), 2)
    f = make_folds(groups, 5, np.random.default_rng(0), dataset="jb")
    for g in range(20):
        assert len(set(f[groups == g])) == 1
    assert set(f) == set(range(5))

def test_too_few_groups_clear_error():                         # Review Focus 4
    with pytest.raises(ValueError, match=r"jb: only 3 groups"):
        make_folds(np.array([0, 0, 1, 1, 2, 2]), 5, np.random.default_rng(0), dataset="jb")

def test_inner_cv_is_grouped(synthetic):
    # twins are identical rows; with LOO the chosen alpha would hit the grid minimum
    X, y, groups = synthetic(twins_identical=True)
    pipe = fit_ridge(X, y, groups, list(np.logspace(-2, 6, 9)))
    assert pipe.named_steps["ridge"].alpha > 1e-2

def test_probe_recovers_signal_and_beats_shuffled(synthetic):
    X, y, groups = synthetic(snr=3.0)
    folds = make_folds(groups, 5, np.random.default_rng(0), dataset="s")
    pred, _ = oof_predict(lambda a, b, g: fit_ridge(a, b, g, [1, 10, 100]), X, y, groups, folds)
    assert spearman(pred, y) > 0.6

def test_average_runs():
    X = np.array([[0., 2.], [2., 0.], [5., 5.], [7., 7.]]); ids = np.array(["a", "a", "b", "b"])
    Xa, u = average_runs(X, ids)
    np.testing.assert_allclose(Xa, [[1., 1.], [6., 6.]])
    assert list(u) == ["a", "b"]
```

- [ ] **Step 2: Run them and confirm they fail.** `pytest tests/test_probe.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement in `positional_probe/probe.py`.** Load activations per layer with `np.load(..., mmap_mode="r")` and cast the selected rows to float32.
- [ ] **Step 4: Run them and confirm they pass.** Expected: PASS.
- [ ] **Step 5: Commit:** `git commit -m "feat: grouped ridge probes, baselines and layer sweep"`

---

### Task 9: Gate, flags and generalization

**Files:**
- Modify: `positional_probe/probe.py`
- Test: `tests/test_probe.py`

**Interfaces:**
- Consumes: `oof.parquet`, `dataset_table`, `group_bootstrap_diff`, `flag_metrics`, `fit_ridge`, `rng(cfg, BOOTSTRAP)`.
- Produces:
  - `gate(p_hat, b1_hat, b2_hat, y, groups, n_boot, gen) -> GateResult(passed: bool, b1: BootResult, b2: BootResult)`. `passed = b1.lo > 0 and b2.lo > 0`.
  - `run_gate_and_generalization(cfg, run) -> None`. Writes:
    - `probes/gate.json`: `{"dataset": "judgebench", "layer": L, "passed": ..., "b1": {...}, "b2": {...}}`, plus a non-gating entry for `rewardbench` under `"report_only"`;
    - `probes/{dataset}/flags.json` (`flag_metrics` at the primary layer);
    - `probes/generalization.parquet` (`train, test, model ∈ {probe, b1, b2}, spearman, r2`) for jb→rb, rb→jb, and jb-gpt→jb-claude. The last excludes from training every `group_key` that appears in the claude split.

    If a dataset is absent (for example `data.datasets: [judgebench]`), its cells are skipped and noted in the JSON.

- [ ] **Step 1: Write the failing tests**

```python
def test_gate_pass_and_fail(synthetic):
    X, y, groups = synthetic(snr=3.0)
    gen = np.random.default_rng(0)
    good = gate(y + gen.normal(0, .1, len(y)), y * 0 + gen.normal(0, 1, len(y)), gen.normal(0, 1, len(y)), y, groups, 500, gen)
    assert good.passed
    bad = gate(gen.normal(0, 1, len(y)), y, y, y, groups, 500, gen)
    assert not bad.passed

def test_gpt_to_claude_excludes_shared_groups(two_split_table):
    train_idx, test_idx = gpt_to_claude_split(two_split_table)
    shared = set(two_split_table[two_split_table.meta_split == "claude"].group_key)
    assert shared.isdisjoint(set(two_split_table.loc[train_idx, "group_key"]))
```

This adds `gpt_to_claude_split(table) -> tuple[np.ndarray, np.ndarray]` to the interface.

- [ ] **Step 2: Run them and confirm they fail.** `pytest tests/test_probe.py -v -k "gate or claude"`. Expected: FAIL.
- [ ] **Step 3: Implement in `positional_probe/probe.py`.**
- [ ] **Step 4: Run them and confirm they pass.** Expected: PASS.
- [ ] **Step 5: Commit:** `git commit -m "feat: gate, flag metrics and generalization tests"`

---

### Task 10: Steering mechanics

**Files:**
- Create: `positional_probe/steer.py`, `tests/test_steer.py`

**Interfaces:**
- Consumes: `get_layers`, fitted ridge `Pipeline`s.
- Produces:
  - `ridge_direction(pipe) -> np.ndarray`: `coef / scaler.scale_`, normalized to unit length.
  - `mean_diff_direction(X, y, q=0.25) -> np.ndarray`: mean of rows with `y ≥` the top-q quantile minus rows with `y ≤` the bottom-q quantile, normalized.
  - `random_directions(d, n, gen) -> np.ndarray [n, d]`: unit Gaussian vectors.
  - `projection_std(X, u) -> float`: `s`.
  - `PrefixCache`: built by `PrefixCache.build(model, input_ids: torch.Tensor [1, T])`. Runs `input_ids[:, :-1]` with `use_cache=True` and stores the `DynamicCache` and the last token id.
    - `.final_logits(model, layer: int | None, delta: torch.Tensor | None) -> torch.Tensor [vocab]` runs only the last token. If `layer` is set, it registers a forward hook on `get_layers(model)[layer]` that subtracts `delta` from `output[0][:, -1, :]`. It then calls `cache.crop(T-1)`, so the cache can be reused.
  - `delta_vector(mode: str, alpha: float, s: float, u: np.ndarray, p_hat: float | None, p_std: float | None) -> np.ndarray`:
    - `"fixed"` → `alpha·s·u`;
    - `"gated"` → `alpha·s·(p_hat/p_std)·u`.

- [ ] **Step 1: Write the failing tests**

```python
def test_ridge_direction_raw_space():
    pipe = make_pipeline(StandardScaler(), Ridge(alpha=1e-6)).fit(np.c_[np.arange(10.), np.arange(10.) * 10], np.arange(10.))
    u = ridge_direction(pipe); assert np.isclose(np.linalg.norm(u), 1.0)
    np.testing.assert_allclose(u, pipe[-1].coef_ / pipe[0].scale_ / np.linalg.norm(pipe[-1].coef_ / pipe[0].scale_))

def test_delta_gated_scales_and_signs():
    u = np.array([1., 0.])
    assert np.allclose(delta_vector("gated", 2., 3., u, p_hat=-1., p_std=2.), [-3., 0.])
    assert np.allclose(delta_vector("gated", 2., 3., u, p_hat=0., p_std=2.), [0., 0.])
    assert np.allclose(delta_vector("fixed", 2., 3., u, None, None), [6., 0.])

@pytest.mark.network
def test_cached_final_token_matches_full_pass_and_alpha0(tiny):
    model, tok, meta = tiny
    ids = tok("User: compare these\nAssistant:", return_tensors="pt").input_ids
    full = model(ids).logits[0, -1]
    pc = PrefixCache.build(model, ids)
    torch.testing.assert_close(pc.final_logits(model, None, None), full, atol=1e-4, rtol=1e-4)
    zero = torch.zeros(meta.d_model)
    torch.testing.assert_close(pc.final_logits(model, 0, zero), full, atol=1e-4, rtol=1e-4)
    moved = pc.final_logits(model, 0, torch.ones(meta.d_model) * 5)
    assert not torch.allclose(moved, full)
    torch.testing.assert_close(pc.final_logits(model, None, None), full, atol=1e-4, rtol=1e-4)  # cache reusable
```

- [ ] **Step 2: Run them and confirm they fail.** `pytest tests/test_steer.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement in `positional_probe/steer.py`.**
- [ ] **Step 4: Run them and confirm they pass.** Expected: PASS.
- [ ] **Step 5: Commit:** `git commit -m "feat: steering directions, hooks and cached final-token runner"`

---

### Task 11: Steering sweep and selection

**Files:**
- Create: `positional_probe/sweep.py`, `tests/test_sweep.py`

**Interfaces:**
- Consumes: `gate.json`, per-fold probes, activations, `dataset_table`, `steer.*`, `render`, `load_model`, `RunDir.check_precision`, `rng(cfg, RANDOM_DIRS)`.
- Produces:
  - `plan_settings(gate_passed: bool, cfg) -> list[Setting]`, where `Setting(direction: str, seed: int, mode: str, layer_offset: int, alpha: float)`.
    - Passed: directions `ridge` and `mean_diff` × modes `fixed` and `gated`, plus `random` × `fixed` × `n_random` seeds.
    - Failed: only `mean_diff` × `fixed` plus `random` × `fixed`.
    - Every combination is crossed with `cfg.steer.layer_offsets` (clipped to valid layers) and `cfg.steer.alphas`.
  - `run_steer(cfg, run) -> None`. For each dataset, fold k and held-out item, for both runs:
    1. build a `PrefixCache` once;
    2. for each setting, compute the direction from fold k's training rows at layer `L + offset` (ridge from `probes/.../layer_{L+off}_fold{k}.joblib`), with `s` from those training rows;
    3. for gated mode, `p̂` comes from the **primary-layer** fold-k probe applied to the cached `last` activation, and `p_std` = std of fold-k training p;
    4. record `logit_x, logit_y, label_mass`.

    Writes `steering/results.parquet` (`dataset, fold, item_id, run, direction, seed, mode, layer, alpha, logit_x, logit_y, label_mass`), including α = 0 rows as the unsteered reference. Then calls `select_settings` and writes `steering/selected.json`. Marks `"steer"` done.
  - `select_settings(results, targets, items, cfg) -> dict[(dataset, direction, seed, mode)] -> {"layer": int, "alpha": float}`. Uses only folds in `cfg.steer.selection_folds`. The objective is to minimize mean |p| recomputed from steered logits (via `compute_targets`), subject to:
    - mean `label_mass ≥ cfg.eval.label_mass_ratio ×` the α = 0 value;
    - for `rewardbench`, the bootstrap lower bound of Δaccuracy (steered − α=0) `> −cfg.eval.noninferiority_pp/100`.

    If nothing is feasible, it selects α = 0 and records `"infeasible": true`.

- [ ] **Step 1: Write the failing tests** (selection uses synthetic `results` frames; no model)

```python
def test_plan_settings_gate_fail_reduced(cfg):
    s = plan_settings(False, cfg)
    assert {(x.direction, x.mode) for x in s} == {("mean_diff", "fixed"), ("random", "fixed")}
    assert {(x.direction, x.mode) for x in plan_settings(True, cfg)} >= {("ridge", "gated"), ("mean_diff", "gated")}

def test_selection_ignores_reporting_folds_and_respects_constraints(synthetic_results):
    res, targets, items, cfg = synthetic_results(
        # alpha=2 gives |p|=0 but label_mass collapses; alpha=1 gives |p|=0.5 with healthy mass;
        # on reporting folds alpha=3 would look best — must not be chosen
    )
    sel = select_settings(res, targets, items, cfg)
    assert sel[("judgebench", "mean_diff", 0, "fixed")]["alpha"] == 1.0

def test_selection_rewardbench_accuracy_constraint(synthetic_results_rb):
    res, targets, items, cfg = synthetic_results_rb()   # alpha=1 lowers |p| but drops accuracy 10pp
    sel = select_settings(res, targets, items, cfg)
    assert sel[("rewardbench", "mean_diff", 0, "fixed")]["alpha"] == 0.0
```

The synthetic-results fixtures live in `conftest.py` and build per-row logits that produce the stated |p|, label_mass and accuracy per (fold, α).

- [ ] **Step 2: Run them and confirm they fail.** `pytest tests/test_sweep.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement in `positional_probe/sweep.py`.**
- [ ] **Step 4: Run them and confirm they pass.** Expected: PASS.
- [ ] **Step 5: Commit:** `git commit -m "feat: steering sweep with leak-free alpha/layer selection"`

---

### Task 12: Evaluate stage (repetition stability, steering metrics, success verdicts)

**Files:**
- Create: `positional_probe/evaluate.py`, `tests/test_evaluate.py`

**Interfaces:**
- Consumes: `steering/selected.json`, `steering/results.parquet`, `targets.parquet`, `metrics.*`, `PrefixCache`, `rng(cfg, SAMPLING)`.
- Produces:
  - `sample_choices(logits: torch.Tensor [vocab], token_x, token_y, n, temperature, gen) -> np.ndarray[int]`: 0 = X, 1 = Y, 2 = other. Samples from the full-vocab softmax.
  - `steering_metrics(rows: pd.DataFrame, items) -> dict`: `mean_p, mean_abs_p, pc, pf, pf_cond, accuracy, ceiling_accuracy, label_mass`.
  - `success_verdict(dataset, steered: dict, unsteered: dict, random_best: dict, delta_acc: BootResult, cfg) -> dict`:
    - `pc_up = steered.pc > unsteered.pc`;
    - `abs_p_down = steered.mean_abs_p < unsteered.mean_abs_p`;
    - `beats_random` = both improvements larger than the best random seed's;
    - `noninferior = delta_acc.lo > −pp/100` (rewardbench only; `None` for judgebench);
    - `acc_gain = delta_acc.mean > 0` (rewardbench only);
    - `label_mass_ok = steered.label_mass ≥ ratio × unsteered.label_mass`;
    - `success` = all non-None checks among `pc_up, abs_p_down, beats_random, noninferior, label_mass_ok`.
  - `run_evaluate(cfg, run) -> None`:
    1. **Repetition stability, unsteered:** for every non-dropped item and run, sample 3 times at T = 1 from cached final logits. Write to `evaluate/rs.json`.
    2. **For each selected setting**, on items in **reporting folds only** (folds not in `selection_folds`): metrics before/after, RS after, Δaccuracy bootstrap over groups, and verdicts. Write `evaluate/steering_table.parquet` and `evaluate/verdicts.json`.
    3. Mark `"evaluate"` done.

- [ ] **Step 1: Write the failing tests**

```python
def test_sample_choices_other_bucket():
    logits = torch.full((10,), -1e9); logits[3] = 0.; logits[7] = 0.
    c = sample_choices(logits, token_x=3, token_y=5, n=200, temperature=1.0, gen=np.random.default_rng(0))
    assert set(np.unique(c)) == {0, 2} and 70 < (c == 0).sum() < 130

def test_success_verdict_judgebench_ignores_accuracy(cfg):
    v = success_verdict("judgebench",
        steered=dict(pc=.8, mean_abs_p=.5, label_mass=.95), unsteered=dict(pc=.6, mean_abs_p=1.5, label_mass=.97),
        random_best=dict(pc=.61, mean_abs_p=1.4), delta_acc=BootResult(-.05, -.09, -.01, 1000), cfg=cfg)
    assert v["noninferior"] is None and v["success"]

def test_success_verdict_rewardbench_noninferiority(cfg):
    v = success_verdict("rewardbench",
        steered=dict(pc=.9, mean_abs_p=.3, label_mass=.95), unsteered=dict(pc=.7, mean_abs_p=1., label_mass=.96),
        random_best=dict(pc=.7, mean_abs_p=1.), delta_acc=BootResult(-.01, -.03, .01, 1000), cfg=cfg)
    assert v["noninferior"] is False and not v["success"]
```

- [ ] **Step 2: Run them and confirm they fail.** `pytest tests/test_evaluate.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement in `positional_probe/evaluate.py`.**
- [ ] **Step 4: Run them and confirm they pass.** Expected: PASS.
- [ ] **Step 5: Commit:** `git commit -m "feat: evaluate stage with repetition stability and success verdicts"`

---

### Task 13: Report

**Files:**
- Create: `positional_probe/report.py`, `tests/test_report.py`

**Interfaces:**
- Consumes: every artifact in the run folder. Missing stages are rendered as "not run".
- Produces: `build_report(run_path: Path) -> Path`. Writes `report.md` and `figures/*.png`, with the sections of spec §10.3 in order:
  1. Data summary (counts, drops by reason, mean label_mass with a **warning line if < 0.9**, RS baseline)
  2. Target distributions (p and |c| histograms, p vs |c| scatter, unsteered PC/PF/accuracy/ceiling)
  3. Layer sweep (Spearman/R² by layer: probe, avg_probe, b1, b2)
  4. Gate (with bootstrap CIs, and an "EXPLORATORY" banner on steering if it failed)
  5. Diagnostics (length, shuffled, tertiles)
  6. Flags
  7. Generalization matrix
  8. Steering table and verdicts

  Includes the PF sign note ("PF > 0 = recency, opposite of p") and the PF normalization note from Task 4. Must run on CPU with no model import.

- [ ] **Step 1: Write the failing test**

```python
def test_report_from_synthetic_run(synthetic_run_dir):       # fixture writes minimal parquet/json artifacts
    out = build_report(synthetic_run_dir)
    text = out.read_text()
    for heading in ["## 1. Data", "## 3. Layer sweep", "## 4. Gate", "## 8. Steering"]:
        assert heading in text
    assert "PF > 0 = recency" in text and (synthetic_run_dir / "figures" / "layer_sweep.png").exists()

def test_report_partial_run(partial_run_dir):                 # only extract done
    assert "not run" in build_report(partial_run_dir).read_text()
```

- [ ] **Step 2: Run it and confirm it fails.** `pytest tests/test_report.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement in `positional_probe/report.py`** (matplotlib, Agg backend).
- [ ] **Step 4: Run it and confirm it passes.** Expected: PASS.
- [ ] **Step 5: Commit:** `git commit -m "feat: markdown report with figures"`

---

### Task 14: CLI and end-to-end smoke test

**Files:**
- Create: `positional_probe/cli.py`, `positional_probe/__main__.py`, `tests/test_cli.py`

**Interfaces:**
- Consumes: `load_config`, `RunDir`, `run_extract`, `run_train`, `run_steer`, `run_evaluate`, `build_report`.
- Produces:
  - `main(argv: list[str] | None = None) -> int`, with subcommands:
    - `run`, `extract`, `train`, `steer`, `evaluate` taking `config` (path);
    - `report` taking `run_dir`.
  - Flags: `--force`, `--model`, `--limit`, `--quant`, `--layers` (comma-separated ints, which restricts extraction and the sweep to those layers).
  - A stage is skipped, with a printed message, if `run.stage_done(stage)` and not `--force`.
  - `run` = extract → train → steer → evaluate → report.
  - `STAGES: dict[str, Callable[[Config, RunDir], None]]`, the single registry that the notebook also uses.

- [ ] **Step 1: Write the failing tests**

```python
def test_override_flags_map_to_config(monkeypatch):
    seen = {}
    monkeypatch.setitem(STAGES, "extract", lambda cfg, run: seen.update(cfg=cfg))
    main(["extract", "configs/tiny_test.yaml", "--limit", "4", "--model", "x/y", "--quant", "none"])
    assert seen["cfg"].data.limit == 4 and seen["cfg"].model.name == "x/y"

@pytest.mark.network
def test_end_to_end_tiny(tmp_path):
    args = ["run", "configs/tiny_test.yaml", "--limit", "12", "--output-dir", str(tmp_path)]
    assert main(args) == 0
    run = tmp_path / "tiny_test"
    for f in ["logits.parquet", "targets.parquet", "probes/gate.json", "steering/selected.json", "evaluate/verdicts.json", "report.md"]:
        assert (run / f).exists()
    mtime = (run / "logits.parquet").stat().st_mtime
    main(args)                                                                 # resumes: nothing recomputed
    assert (run / "logits.parquet").stat().st_mtime == mtime
```

Add a global `--output-dir` flag so the test can point at `tmp_path`.

- [ ] **Step 2: Run them and confirm they fail.** `pytest tests/test_cli.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement in `positional_probe/cli.py` and `__main__.py`.**
- [ ] **Step 4: Run them and confirm they pass**, including network: `pytest tests/test_cli.py -v`. Expected: PASS. Then run the whole suite: `pytest -v`. Expected: all PASS.
- [ ] **Step 5: Commit:** `git commit -m "feat: CLI with resumable stages and end-to-end smoke test"`

---

### Task 15: Real configs, notebook and README

**Files:**
- Create: `configs/llama32_3b_smoke.yaml`, `configs/llama31_8b_judgebench_rewardbench.yaml`, `notebooks/02_judge_position_bias.ipynb`, `tests/test_notebook.py`
- Modify: `README.md` (notebook table row for 02: "planned" → "ready"; a new "Running the package" section)

**Interfaces:**
- Consumes: `STAGES`, `load_config`, `RunDir`, `build_report`.
- Produces:
  - `llama32_3b_smoke.yaml`: `meta-llama/Llama-3.2-3B-Instruct`, `quant: auto`, `data.limit: 40`, otherwise defaults.
  - `llama31_8b_judgebench_rewardbench.yaml`: `meta-llama/Llama-3.1-8B-Instruct`, `quant: auto`, full data, `steer.alphas: [-8, -4, -2, -1, 0, 1, 2, 4, 8]`.
  - Notebook cells, in order:
    1. Markdown intro linking the spec, with Colab GPU and `HF_TOKEN` setup (same wording style as notebook 01)
    2. `pip install git+https://github.com/<owner>/probing-tests` (or `pip install -e ..` when run from a clone), behind a flag
    3. Choose config + overrides (default: the 3B smoke config)
    4. One cell per stage calling `STAGES[name](cfg, run)`, each followed by a cell that displays that stage's key table or plot from the run folder
    5. `build_report` and show `report.md`

    The notebook holds no pipeline logic.

- [ ] **Step 1: Write the failing test**

```python
def test_notebook_structure():
    nb = nbformat.read("notebooks/02_judge_position_bias.ipynb", as_version=4)
    nbformat.validate(nb)
    src = "\n".join(c.source for c in nb.cells if c.cell_type == "code")
    for stage in ["extract", "train", "steer", "evaluate"]:
        assert f'STAGES["{stage}"]' in src
    assert "def " not in src            # no pipeline logic defined in the notebook

def test_real_configs_load():
    for p in ["configs/llama32_3b_smoke.yaml", "configs/llama31_8b_judgebench_rewardbench.yaml"]:
        assert load_config(p).model.quant == "auto"
```

- [ ] **Step 2: Run it and confirm it fails.** `pytest tests/test_notebook.py -v`. Expected: FAIL.
- [ ] **Step 3: Create the configs, the notebook (build it with a short nbformat script in the scratchpad, not committed), and the README section** (CLI usage from spec §10.1, plus the run-folder layout from §10.2).
- [ ] **Step 4: Run it and confirm it passes.** `pytest tests/test_notebook.py -v`. Expected: PASS. Optionally execute the notebook against `tiny_test.yaml`: `jupyter nbconvert --to notebook --execute notebooks/02_judge_position_bias.ipynb --ExecutePreprocessor.timeout=1200` with the config cell overridden through the `PP_CONFIG=configs/tiny_test.yaml` env var. Expected: completes without error.
- [ ] **Step 5: Commit:** `git commit -m "feat: real configs, Colab notebook and README"`
