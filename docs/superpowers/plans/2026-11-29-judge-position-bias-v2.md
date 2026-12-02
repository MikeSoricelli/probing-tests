# Position-bias probe v2 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Rework `positional_probe` into a reasoning-first judge with a forced readout, binary per-run position-bias labels, a logistic probe gated on held-out JudgeBench, slot-contrast steering during generation, and a multi-GPU vLLM generation path.

**Architecture:** Stages stay resumable over one run folder (`generate → extract → train → steer → evaluate`, then `report`). `generate` writes reasoning text (HF or vLLM); `extract` runs one teacher-forced HF pass over prompt + reasoning + stub to get readout logits and activations at `pre` and `readout`; `targets` turns logits into quality drops and labels; `probe` trains on the pool and gates on JudgeBench; steering regenerates under HF hooks. GPU stages can split by item across N GPUs through one `shard` module.

**Tech Stack:** Python ≥ 3.10, PyTorch, HF `transformers` ≥ 4.56, scikit-learn, pandas/pyarrow, `datasets`, optional `vllm`.

**Spec:** [`docs/superpowers/specs/2026-11-27-judge-position-bias-v2-design.md`](../specs/2026-11-27-judge-position-bias-v2-design.md) (cited below as §N). Read it alongside this plan.

## Global Constraints

- Branch `judge-position-bias-spec`. Every commit message ends with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- Models: debug on `meta-llama/Llama-3.2-3B-Instruct`, real run on `meta-llama/Llama-3.1-8B-Instruct`, `quant: none`, `dtype: bfloat16`. Unit tests use `hf-internal-testing/tiny-random-LlamaForCausalLM` (`configs/tiny_test.yaml`).
- Stub string, exactly: `"\n\nFinal verdict: Response"`. Truncation marker, exactly: `"Final verdict"`.
- Quality: run fails if `label_mass < 0.9` or `d == 0`. Drop budget 5% of pairs per source (`dataset`), JudgeBench included. Near-tie ε = 0.5 logits; sensitivity at {0, 0.25, 0.5, 1}.
- Generation: greedy, `max_new_tokens = 512`; `max_prompt_tokens = 6144` (prompt only; longer prompts dropped as `too_long`).
- Sampled check: 200 pool pairs, k = 3, T = 1.
- Probe: `StandardScaler → LogisticRegression(class_weight="balanced")`, C ∈ `np.logspace(-4, 2, 7)`, inner and outer folds grouped by `group_key`; 5 outer folds; primary position `pre`, primary layer `n_layers // 2`; bootstrap ≥ 2,000.
- Steering: α ∈ {0, 1, 2, 4, 8} in units of `s`; layers {L−4, L, L+4}; directions × modes: slot (fixed, gated), detection (fixed, gated), random seeds 0 and 1 (fixed). Selection set 150 pairs from pool folds {0, 1}; reporting sets: all kept JudgeBench + 300 pairs from pool folds {2, 3, 4}. Slot groups need ≥ 30 runs each; one-sided when ≥ 80% of positives share a slot.
- Selection constraints: label_mass ≥ 0.9 × unsteered; accuracy Δ lower bound ≥ −2 pp; mean reasoning_tokens ≥ 0.5 × unsteered; hit_limit rate ≤ unsteered + 10 pp.
- Yield check: 500 pool pairs (source-stratified) + 100 JudgeBench pairs (quality only). Stop if mean label mass < 0.9, any source over budget, or projected positives < 150. Reserve rule: projected positives < 300 or smaller slot group < 30.
- Seeds: every random draw uses `rng(cfg, PURPOSE)` from `config.py`. New purposes: `YIELD_SAMPLE=8, STEER_SETS=9, LEARNING_CURVE=10, MATCH=11, SAMPLED=12`.
- `vllm` is imported only inside `positional_probe/generate_vllm.py`. Tests needing a GPU carry `@pytest.mark.gpu` (register the marker in `pyproject.toml`); tests downloading models keep `@pytest.mark.network`.
- Anything named in a commit or report must not include the user's personal details.

## Review Focus

1. **The model writes `Final verdict: Response Fox` mid-generation and keeps going.** Expected: truncate at the first `Final verdict`, drop everything after it including the label, then append the stub. (Test in Task 3.)
2. **The label token merges with the stub.** For example, `"Response"` + `" Fox"` may tokenize differently than the label alone. Expected: the label pool is filtered against the stub as the prefix, so `token_id` is the token emitted after the stub. (Test in Task 3.)
3. **A multi-GPU worker dies partway.** Expected: merge refuses when any shard is missing or its metadata differs, and re-running redoes only the missing shards. (Test in Task 5.)
4. **A source with zero positives**, such as RewardBench Chat in leave-one-source-out, or a bootstrap resample with one class. Expected: AUROC is NaN, never a crash, and the resample is skipped. (Test in Task 11.)
5. **Prompt fits but prompt + 512 + stub is near the model limit.** Expected: the `too_long` check uses the prompt only, and the readout pass never truncates. A readout sequence that would exceed `model.config.max_position_embeddings` raises with the item id. (Test in Task 7.)

---

## Phase 0

### Task 0: Preserve v1

**Files:** `configs/llama31_8b_judgebench_rewardbench.yaml` (pending change), `docs/superpowers/specs/2026-11-27-judge-position-bias-v2-design.md`, this plan.

- [ ] **Step 1: Commit the pending config change and tag v1**

```bash
git add configs/llama31_8b_judgebench_rewardbench.yaml
git commit -m "chore: record quant none used by the v1 run" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
git tag v1
```

- [ ] **Step 2: Commit the v2 spec and plan**

```bash
git add docs/superpowers/specs/2026-11-27-judge-position-bias-v2-design.md docs/superpowers/plans/2026-11-29-judge-position-bias-v2.md
git commit -m "docs: v2 design and implementation plan" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

Expected: `git tag --list v1` prints `v1`; `git status` is clean.

---

## Phase 1: data, judge, labels, yield check

### Task 1: Config v2

**Files:**
- Modify: `positional_probe/config.py`
- Modify: `configs/tiny_test.yaml`, `configs/llama32_3b_smoke.yaml`, `configs/llama31_8b_judgebench_rewardbench.yaml` (rename to `configs/llama31_8b_v2.yaml`), add `configs/llama32_3b_v2.yaml`
- Test: `tests/test_config.py`

**Interfaces:**
- Produces dataclasses (frozen):
  - `DataCfg(pool: list[str] = ["rb-chat", "rb-chat-hard", "rb-reasoning", "mt-bench"], test: list[str] = ["judgebench"], reserve: list[str] = [], limit: int | None = None, sample: str | None = None)`. `sample` is `None` or `"yield"`.
  - `PromptCfg(template: str = "v2", label_candidates: list[str] = [])`.
  - `GenerateCfg(engine: str = "hf", max_new_tokens: int = 512, num_gpus: int = 1, batch_size: int = 8)`.
  - `QualityCfg(min_label_mass: float = 0.9, drop_budget: float = 0.05, eps: float = 0.5, eps_grid: list[float] = [0, 0.25, 0.5, 1])`.
  - `ProbeCfg(primary_layer: int | None = None, layers: list[int] | None = None, positions: list[str] = ["pre", "readout"], primary_position: str = "pre", n_splits: int = 5, C_grid: list[float] = logspace(-4, 2, 7), n_boot: int = 2000, pca_k: list[int] = [64, 128, 256], curve_fracs: list[float] = [0.25, 0.5, 0.75, 1.0])`.
  - `SteerCfg(layer_offsets=[-4, 0, 4], alphas=[0, 1, 2, 4, 8], n_random=2, selection_folds=[0, 1], reporting_folds=[2, 3, 4], selection_n=150, reporting_pool_n=300, slot_min=30, one_sided=0.8)`.
  - `EvalCfg(sampled_n=200, sampled_k=3, sampled_temperature=1.0, noninferiority_pp=2.0, label_mass_ratio=0.9, min_reasoning_ratio=0.5, max_hit_limit_pp=10.0)`.
  - `YieldCfg(n_pool=500, n_test=100, min_positives=150, reserve_positives=300)`.
  - `ModelCfg.max_prompt_tokens` default becomes `6144`.
  - `Config` gains `generate`, `quality`, `yield_` (YAML key `yield`) sections. `ProbeCfg.ridge_alphas` and `PromptCfg.min_label_mass` are removed.
  - Purpose constants as listed in Global Constraints.

- [ ] **Step 1: Write failing tests**

```python
def test_v2_defaults():
    cfg = load_config("configs/llama31_8b_v2.yaml")
    assert cfg.generate.max_new_tokens == 512 and cfg.generate.engine == "hf"
    assert cfg.quality.min_label_mass == 0.9 and cfg.quality.drop_budget == 0.05 and cfg.quality.eps == 0.5
    assert cfg.steer.alphas == [0, 1, 2, 4, 8] and cfg.steer.n_random == 2
    assert cfg.probe.primary_position == "pre" and cfg.model.max_prompt_tokens == 6144
    assert cfg.yield_.n_pool == 500 and cfg.yield_.n_test == 100

def test_engine_changes_hash():
    a = load_config("configs/tiny_test.yaml")
    b = load_config("configs/tiny_test.yaml", {"generate.engine": "vllm"})
    assert config_hash(a) != config_hash(b)

def test_yield_key_maps_to_yield_section(tmp_path):
    p = tmp_path / "c.yaml"; p.write_text("name: x\nmodel: {name: m}\nyield: {n_pool: 10}\n")
    assert load_config(p).yield_.n_pool == 10
```

- [ ] **Step 2: Run** `pytest tests/test_config.py -v`. Expected: FAIL (missing sections or file).
- [ ] **Step 3: Implement** the dataclasses and the `yield` → `yield_` key mapping in `load_config`. Write the four configs: `tiny_test.yaml` keeps the tiny model, `n_splits: 2`, `n_boot: 50`, `max_new_tokens: 16`, `selection_n: 4`, `reporting_pool_n: 4`, `slot_min: 1`, `yield: {n_pool: 8, n_test: 4}`; the 3B and 8B v2 configs set only `name` and `model`.
- [ ] **Step 4: Run** `pytest tests/test_config.py -v`. Expected: PASS. Other test modules that use removed fields will fail until their tasks; that is expected. References to the renamed 8B config in the README, notebook and tests are updated in Task 19.
- [ ] **Step 5: Commit** `feat: v2 config sections (generate, quality, yield, steering grid)`.

### Task 2: Data sources, dedup, roles

**Files:**
- Modify: `positional_probe/data.py`
- Test: `tests/test_data.py`

**Interfaces:**
- `ITEM_COLUMNS` gains `role` (∈ {"pool", "test"}). `dataset` takes the source family names: `rb-chat`, `rb-chat-hard`, `rb-reasoning`, `mt-bench`, `judgebench`. `source` keeps the subset name.
- `REWARDBENCH_SUBSETS: dict[str, tuple[str, ...]]`, with keys `rb-chat` (v1 tuple), `rb-chat-hard` (`mt-bench-hard, llmbar-natural, llmbar-adver-neighbor, llmbar-adver-GPTInst, llmbar-adver-GPTOut, llmbar-adver-manual`), `rb-reasoning` (`math-prm, hep-cpp, hep-go, hep-java, hep-js, hep-python, hep-rust`).
- `normalize_rewardbench(rows, family: str, gen) -> DataFrame` keeps only that family's subsets.
- `normalize_mtbench(rows) -> DataFrame`: turn 1 only, one item per (question_id, unordered model pair), gold = majority winner, pairs with tied vote counts or majority `tie*` dropped. The item uses the question text and the two turn-1 answers. `group_key` comes from the question. Verify field names against `lmsys/mt_bench_human_judgments` before coding (expected: `question_id, model_a, model_b, winner, conversation_a, conversation_b, turn`).
- `dedup(items: DataFrame) -> DataFrame`: key = (`group_key`, frozenset of normalized responses). Keeps the first occurrence in source order `rb-chat-hard, rb-reasoning, rb-chat, mt-bench`.
- `exclude_test_groups(pool: DataFrame, test: DataFrame) -> DataFrame` removes pool rows whose `group_key` is in `test`.
- `load_items(cfg) -> DataFrame` loads `cfg.data.pool` (role pool) and `cfg.data.test` (role test), then applies dedup, exclusion, `limit`, and the yield sample when `cfg.data.sample == "yield"`. The yield sample is `n_pool` pool pairs split evenly across pool families (remainder to the largest family; a family smaller than its share contributes all its rows) plus `n_test` JudgeBench pairs, using `rng(cfg, YIELD_SAMPLE)`.

- [ ] **Step 1: Write failing tests** (pure functions on hand-built rows; no network):
  - `test_rewardbench_family_filter`: rows from `llmbar-natural` and `alpacaeval-easy` give only the first under `rb-chat-hard`.
  - `test_mtbench_majority_and_ties`: three votes A, A, B give one item with gold = A's response. Two votes A, B give no item. A `tie` majority gives no item. Turn 2 rows are ignored.
  - `test_dedup_cross_source`: the same question and responses in `rb-chat` and `mt-bench` with X/Y swapped give one row, from `rb-chat`.
  - `test_pool_excludes_judgebench_groups`: a pool item with a JudgeBench `group_key` is removed.
  - `test_yield_sample_stratified`: with 4 families of 1,000 rows and `n_pool=500`, each family gets 125; with one family of 50, it contributes 50 and the others share 450.
- [ ] **Step 2: Run** `pytest tests/test_data.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement** in `data.py`.
- [ ] **Step 4: Run** `pytest tests/test_data.py -v`. Expected: PASS.
- [ ] **Step 5: Commit** `feat: Chat Hard, Reasoning and MT-Bench loaders with dedup and pool/test roles`.

### Task 3: Template v2, stub, readout text

**Files:**
- Modify: `positional_probe/prompts.py`
- Test: `tests/test_prompts.py`

**Interfaces:**
- `STUB = "\n\nFinal verdict: Response"`, `MARKER = "Final verdict"`.
- `TEMPLATES["v2"]` asks the model to compare by label only, reason briefly, and end with `Final verdict: Response <label>` (wording is the builder's call within §5.1). The `v1` template is removed.
- `build_label_pool(tokenizer, candidates, prefix)` is unchanged in signature. Callers now pass `prefix = generation_prefix(...) + "Some reasoning." + STUB`.
- `readout_text(prompt_text: str, generation: str) -> tuple[str, str]` returns `(prompt_text + truncated + STUB, stop_reason)`. `stop_reason` ∈ {`"final_verdict"`, `"limit"`, `"eos"`}; the caller passes `"limit"`/`"eos"` through `truncate_generation`.
- `truncate_generation(generation: str, hit_limit: bool) -> tuple[str, str]`: cuts at the first `MARKER` and strips trailing whitespace.
- `parse_written_verdict(generation: str, labels: tuple[str, str]) -> str | None`: the label word right after the first `Final verdict: Response`, else `None`.

- [ ] **Step 1: Write failing tests**

```python
def test_truncate_at_first_marker():
    g = "A is wrong.\nFinal verdict: Response Fox\nActually Owl."
    t, why = truncate_generation(g, hit_limit=False)
    assert t == "A is wrong." and why == "final_verdict"

def test_readout_ends_with_stub():
    text, _ = readout_text("PROMPT", "reasoning Final verdict: Response Fox")
    assert text == "PROMPTreasoning" + STUB

def test_written_verdict():
    assert parse_written_verdict("x Final verdict: Response Owl", ("Fox", "Owl")) == "Owl"
    assert parse_written_verdict("no verdict", ("Fox", "Owl")) is None

@pytest.mark.network
def test_label_pool_single_token_after_stub(tok):
    prefix = generation_prefix(tok, True) + "Some reasoning." + STUB
    for lab in build_label_pool(tok, DEFAULT_LABEL_CANDIDATES, prefix):
        ids = tok(prefix + lab.text, add_special_tokens=False).input_ids
        assert ids[-1] == lab.token_id and len(ids) == len(tok(prefix, add_special_tokens=False).input_ids) + 1
```

  Also, `test_v2_refers_by_label_only`: the rendered v2 prompt contains neither `"first"`, `"second"`, `"above"` nor `"below"`.
- [ ] **Step 2: Run** `pytest tests/test_prompts.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement.** `truncate_generation` returns `"limit"` if `hit_limit`, else `"eos"`, when no marker is found.
- [ ] **Step 4: Run** `pytest tests/test_prompts.py -v`. Expected: PASS.
- [ ] **Step 5: Commit** `feat: v2 judge template, readout stub and truncation`.

### Task 4: HF generate stage

**Files:**
- Create: `positional_probe/generate.py`
- Test: `tests/test_generate.py`

**Interfaces:**
- `GEN_COLUMNS = ["item_id", "run", "setting", "engine", "text", "n_gen_tokens", "stop_reason", "hit_limit", "written_verdict"]`. `setting` is `"unsteered"` or `"sampled-{j}"` (steering uses its own setting ids, Task 15).
- `prompt_table(cfg, run, tokenizer) -> DataFrame` has columns `item_id, run, prompt, n_prompt_tokens, too_long`. It loads items, builds the label pool, assigns labels, writes `items.parquet`, and renders both runs. vLLM (Task 6) uses this same function, so prompt strings are identical.
- `generate_hf(model, tokenizer, prompts: list[str], max_new_tokens: int, batch_size: int, hook_factory=None, do_sample=False, temperature=1.0, seed=None) -> list[tuple[str, int, bool]]` returns `(text, n_gen_tokens, hit_limit)` per prompt, in input order. It left-pads, sorts by length internally, and stops on EOS. `hook_factory(batch_idx) -> contextmanager | None` is the steering seam used in Task 15.
- `run_generate(cfg, run, shard: tuple[int, int] | None = None) -> None` writes `generations.parquet` (or a shard chunk, Task 5) for unsteered runs plus the sampled check (`sampled_n` pool pairs, `sampled_k` samples, `rng(cfg, SAMPLED)`), then calls `run.mark_done("generate")`.

- [ ] **Step 1: Write failing tests** (`@pytest.mark.network`, tiny model):
  - `test_greedy_deterministic_and_padding_invariant`: generating prompts `[short, long]` together equals generating each alone (same text).
  - `test_generate_stage_schema(tmp_path)`: `run_generate` on `tiny_test.yaml` writes `GEN_COLUMNS`. Every non-`too_long` (item, run) has exactly one `unsteered` row. Sampled rows number `min(sampled_n, n_pool_pairs) * 2 * k`.
  - `test_too_long_not_generated`: with `model.max_prompt_tokens: 64`, `too_long` rows have no generation.
- [ ] **Step 2: Run** `pytest tests/test_generate.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement** `generate.py`. Move the label-pool, label-assignment and `items.parquet` code out of `extract.py` into `prompt_table`.
- [ ] **Step 4: Run** `pytest tests/test_generate.py -v`. Expected: PASS.
- [ ] **Step 5: Commit** `feat: HF generate stage with sampled check`.

### Task 5: Sharding across GPUs

**Files:**
- Create: `positional_probe/shard.py`
- Modify: `positional_probe/cli.py` (hidden `_worker` subcommand, `--gpus` flag)
- Test: `tests/test_shard.py`

**Interfaces:**
- `shard_items(item_ids: list[str], n_tokens: list[int], n: int, k: int) -> list[str]`: sort by `n_tokens` descending, deal round-robin, return shard k. Both runs of an item always go to the same shard.
- `chunk_path(run, stage: str, k: int, n: int) -> Path` = `run.path / "shards" / stage / f"shard_{k:02d}-of-{n:02d}.parquet"`, with a `.json` sidecar `{model, quant, dtype, engine, config_hash, gpu}`.
- `write_chunk(run, stage, k, n, df, meta: dict) -> None` writes atomically (reuse `_write_parquet_atomic`; move it into `shard.py`, and `sweep.py` imports it).
- `merge_chunks(run, stage, n) -> DataFrame`. It raises `ShardError` naming the missing shard indices, or the keys whose metadata differ (all keys except `gpu`). It returns the concatenation and records the per-shard `gpu` list in `metadata.json` under `shards.<stage>`.
- `launch_workers(stage: str, config_path: Path, n: int, overrides: dict) -> None` spawns `python -m positional_probe _worker <stage> <config> --shard k/n` with `CUDA_VISIBLE_DEVICES=k`, skipping k whose chunk exists. It waits and raises `ShardError` listing failed k.
- CLI: GPU stages (`generate`, `extract`, `steer`, `evaluate`) with `--gpus N > 1` call `launch_workers`, then the stage's own merge, then `mark_done`.

- [ ] **Step 1: Write failing tests** (CPU only):
  - `test_shards_partition`: for n = 4, the union of shards equals all ids and the shards are pairwise disjoint.
  - `test_merge_refuses_missing`: chunks for k = 0, 1, 3 of 4 raise `ShardError` mentioning `2`.
  - `test_merge_refuses_mismatched_meta`: differing `dtype` raises. Differing `gpu` does not raise, and both values are recorded.
  - `test_launch_skips_done_shards(monkeypatch)`: with `subprocess.Popen` patched, existing chunk k = 1 is not relaunched.
- [ ] **Step 2: Run** `pytest tests/test_shard.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** `pytest tests/test_shard.py tests/test_sweep.py -v`. Expected: PASS.
- [ ] **Step 5: Commit** `feat: per-GPU sharding with metadata-checked merge`.

### Task 6: vLLM generation command

**Files:**
- Create: `positional_probe/generate_vllm.py`
- Modify: `positional_probe/cli.py`, `pyproject.toml` (extra `vllm = ["vllm"]`, marker `gpu`)
- Test: `tests/test_generate_vllm.py`

**Interfaces:**
- `vllm_requests(table: DataFrame, cfg) -> list[tuple[str, dict]]`: `(prompt, sampling_kwargs)` per request. Greedy rows use `temperature=0, max_tokens=max_new_tokens, stop=[MARKER]`. Sampled rows use `n=sampled_k, temperature=sampled_temperature, seed=<from rng(cfg, SAMPLED)>`. This is pure and testable without vLLM.
- `run_generate_vllm(cfg, run, shard: tuple[int, int]) -> None`: one `vllm.LLM(model, dtype=cfg.model.dtype)` per worker. Output passes through `truncate_generation` and `parse_written_verdict`, giving rows with `engine="vllm"` and `GEN_COLUMNS`, written via `write_chunk`.
- CLI `generate-vllm <config> --gpus N` sets the override `generate.engine=vllm` (required: if the config says `hf` the command errors and says to set it), launches N workers, merges into `generations.parquet`, and marks `generate` done.

- [ ] **Step 1: Write failing tests:**
  - `test_vllm_and_hf_prompts_identical(tmp_path)`: the `prompt` column from `prompt_table` feeds both `vllm_requests` and the HF path, and the strings are equal byte for byte (`network`, tiny tokenizer).
  - `test_vllm_requests_params`: greedy rows have `temperature == 0` and `stop == ["Final verdict"]`; sampled rows have `n == 3`.
  - `test_vllm_import_isolated`: `import positional_probe.cli` does not import `vllm` (check `sys.modules`).
  - `@pytest.mark.gpu test_vllm_schema`: two tiny items produce `GEN_COLUMNS` with `engine == "vllm"`.
- [ ] **Step 2: Run** `pytest tests/test_generate_vllm.py -v -m "not gpu"`. Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** the same command. Expected: PASS.
- [ ] **Step 5: Commit** `feat: multi-GPU vLLM generation command`.

### Task 7: Teacher-forced readout extract

**Files:**
- Modify: `positional_probe/extract.py`
- Test: `tests/test_extract.py`

**Interfaces:**
- `POSITIONS = ("pre", "readout")`.
- `extract_batch(model, tokenizer, prompts: list[str], full_texts: list[str], token_pairs, layers, hook_factory=None) -> BatchOut`. `pre` = index of the last prompt token in the padded frame. `readout` = last token. `BatchOut` also carries `n_prompt_tokens`. `hook_factory` is used by steering (Task 15).
- `run_extract(cfg, run, shard=None) -> None` reads `generations.parquet`:
  - `unsteered` rows: logits, label mass and activations at both positions for `probe.layers` (or all layers).
  - `sampled-*` rows: logits only.
  - It writes `logits.parquet` with columns `item_id, run, setting, logit_x, logit_y, label_mass, n_prompt_tokens, reasoning_tokens, hit_limit, stop_reason, written_verdict, written_agrees, drop_reason`. It also writes `activations/<pos>/layer_XX.npy`, `activations/index.parquet` and `targets.parquet` (via Task 8).
  - With `shard`, each worker writes its own activation chunk files and the merge concatenates them.

- [ ] **Step 1: Write failing tests** (`network`, tiny model):
  - `test_pre_and_readout_indices_under_padding`: batch vs alone activations match at `pre` and `readout` (atol 1e-3). `pre` equals the activation at the last prompt token when the prompt runs alone.
  - `test_readout_logits_follow_stub`: the readout logits equal the last-position logits of a plain forward pass over `full_text`.
  - `test_overlong_readout_raises`: a full text longer than `max_position_embeddings` raises `ValueError` naming the item id (Review Focus 5).
  - `test_sampled_rows_no_activations`: the index has only `unsteered` rows.
- [ ] **Step 2: Run** `pytest tests/test_extract.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement.** Remove the `end_first`/`end_second` positions and `Rendered` end offsets (no longer used).
- [ ] **Step 4: Run** `pytest tests/test_extract.py -v`. Expected: PASS.
- [ ] **Step 5: Commit** `feat: teacher-forced readout extract at pre and readout positions`.

### Task 8: Quality gate and labels

**Files:**
- Modify: `positional_probe/targets.py`
- Test: `tests/test_targets.py`

**Interfaces:**
- `compute_targets(logits, items, quality: QualityCfg) -> DataFrame` produces one row per pair (unsteered setting) with columns `item_id, dataset, role, group_key, d1, d2, p, c, c_gold, abs_c, consistent, y1, y2, slot, dropped, drop_reason`.
  - `drop_reason` ∈ {`too_long`, `label_mass`, `tie`, `near_tie`, `None`}. `too_long`/`label_mass`/`tie` are checked in that order, either run.
  - `near_tie`: `abs_c < quality.eps`.
  - `c_gold` is NaN when gold is missing.
- Label rule (§6): run verdict r picks X iff `(r == 1 and d1 > 0) or (r == 2 and d2 < 0)`; reference picks X iff `c > 0`; `y_r = verdict_r != reference`. `slot` = `"primacy"` if the positive run has `d_r > 0`, `"recency"` otherwise, `None` for consistent pairs.
- `class DropBudgetError(RuntimeError)`, raised by `train` (Task 11) and printed by the CLI (Task 19).
- `budget_breaches(targets, budget: float) -> list[tuple[str, float, str]]` returns `(dataset, rate, top_reason)` for datasets whose `label_mass` + `tie` drop rate exceeds `budget`. `near_tie` and `too_long` don't count toward the budget.
- `eps_sensitivity(targets_raw, grid) -> DataFrame` reports pair counts, positives and PC per ε.

- [ ] **Step 1: Write failing tests:**

```python
def test_consistent_pair_labels_zero():
    t = targets_from(d1=2.0, d2=-2.0)          # picks X both times
    assert (t.y1[0], t.y2[0], t.slot[0]) == (False, False, None)

def test_primacy_flip_labels_the_run_against_c():
    t = targets_from(d1=3.0, d2=1.0)          # c = 1 > 0 → reference X; run 2 picks Y (first slot)
    assert (t.y1[0], t.y2[0], t.slot[0]) == (False, True, "primacy")

def test_recency_flip():
    t = targets_from(d1=-1.0, d2=-3.0)        # c = 1; run 1 picks Y (second slot)
    assert (t.y1[0], t.y2[0], t.slot[0]) == (True, False, "recency")

def test_tie_and_near_tie_and_mass():
    assert targets_from(d1=0.0, d2=-1.0).drop_reason[0] == "tie"
    assert targets_from(d1=0.4, d2=0.0001).drop_reason[0] == "near_tie"   # |c| < 0.5
    assert targets_from(d1=2, d2=-2, mass=0.85).drop_reason[0] == "label_mass"

def test_budget_counts_quality_drops_only():
    # 10 judgebench pairs: 1 label_mass drop (10%) breaches 5%; near_tie drops ignored
    assert budget_breaches(t10, 0.05) == [("judgebench", 0.1, "label_mass")]
```

  `targets_from` is a test helper that builds `logits` and `items` for one pair. Also keep the v1 sign-convention test (`p = d1 + d2`, first minus second) adapted to the new signature.
- [ ] **Step 2: Run** `pytest tests/test_targets.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** `pytest tests/test_targets.py -v`. Expected: PASS.
- [ ] **Step 5: Commit** `feat: quality gate, drop budget and per-run position-driven labels`.

### Task 9: Yield check

**Files:**
- Create: `positional_probe/yield_check.py`
- Modify: `positional_probe/cli.py`
- Test: `tests/test_yield_check.py`

**Interfaces:**
- `yield_summary(targets, logits, items, pool_sizes: dict[str, int], ycfg: YieldCfg, quality: QualityCfg) -> dict` returns:
  - `per_source` (pool): label mass, drop rate, PC, positive rate, primacy share, mean reasoning tokens, hit_limit rate.
  - `test_quality` (JudgeBench): label mass, drop rate, mean reasoning tokens, hit_limit rate only.
  - `projected_positives` = Σ over pool families f of (positive pairs in the sample from f / sampled pairs from f) × `pool_sizes[f]` (sampled pairs include dropped ones, so drop rates are already reflected). `projected_slot_min` = the same projection for the smaller slot group.
  - `stop_reasons: list[str]` and `reserve_triggered: bool`.
- When `role == "test"`, the yield run's `targets.parquet` has `y1, y2, slot, consistent, c, c_gold, p` set to null, so JudgeBench labels are never computed or shown at this stage (§10).
- CLI `yield-check <config> [--engine vllm] [--gpus N]` uses run name `<name>-yield` with `data.sample=yield`. It runs generate (or generate-vllm) and extract, then writes `yield.json` and `yield.md`. Exit code is 2 when `stop_reasons` is non-empty, and the reasons are printed.

- [ ] **Step 1: Write failing tests** on synthetic targets:
  - `test_test_role_has_no_labels`: the summary's `test_quality` keys are exactly the four quality keys, and the yield-run targets for test rows have null `y1`.
  - `test_stop_on_low_projection`: one family, 2 positives in 100 sampled pairs, `pool_sizes={"rb-chat": 3000}`, gives `projected_positives == 60` and `"projected positives 60 < 150"` in `stop_reasons`.
  - `test_reserve_trigger`: 250 projected positives gives `reserve_triggered`. 400 projected with a smaller slot group of 20 also triggers.
  - `test_stop_on_budget_breach`: a breach in JudgeBench adds a stop reason naming `judgebench`.
- [ ] **Step 2: Run** `pytest tests/test_yield_check.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** `pytest tests/test_yield_check.py -v`. Expected: PASS.
- [ ] **Step 5: Commit** `feat: yield-check command with stop and reserve rules`.

### Checkpoint A (owner): 3B yield check

- [ ] Run `python -m positional_probe yield-check configs/llama32_3b_v2.yaml` (add `--engine vllm --gpus N` on RunPod).
- [ ] Share `runs/llama32_3b_v2-yield/yield.md` with the owner. **Stop here** if the command exits 2, or if the owner wants changes to the prompt. If `reserve_triggered`, do Task 10 before phase 2.

### Task 10 (only if the reserve rule triggers): Reserve loaders

**Files:** `positional_probe/data.py`, `tests/test_data.py`

**Interfaces:** `normalize_<name>(rows, gen) -> DataFrame` for `ppe-correctness`, `rm-bench`, `arena`, `helpsteer3`, `ultrafeedback`, each selectable in `cfg.data.reserve` (appended to the pool). Selection rules are in §4.1: Arena gets close-rated pairs or ties (gold NaN for ties), HelpSteer3 gets "slightly better" pairs only, UltraFeedback gets the smallest score gap per prompt. Verify fields on the HF server first.

- [ ] **Step 1:** For each loader, a test of its selection rule on hand-built rows. A PPE row whose question matches a JudgeBench `group_key` must be excluded by `exclude_test_groups`.
- [ ] **Step 2–4:** Fail, implement one loader at a time in the order the yield check indicates (§10 reserve rule), pass.
- [ ] **Step 5:** After each loader, rerun `yield-check` with `data.reserve=[...]` on a 200-pair sample of the new source. Commit `feat: <name> reserve loader`.

---

## Phase 2: probe, gate, diagnostics

### Task 11: Logistic probe, baselines, sweep

**Files:**
- Modify: `positional_probe/probe.py`, `positional_probe/metrics.py`
- Test: `tests/test_probe.py`, `tests/test_metrics.py`

**Interfaces:**
- `metrics.auroc(score, y) -> float` returns NaN if `y` has one class. `metrics.pr_auc(score, y) -> float` does the same. `group_bootstrap_diff` already skips NaN resamples; keep that behaviour.
- `make_folds(groups, strata, n_splits, gen, *, dataset)` uses `StratifiedGroupKFold` on pair-level `strata` = pair is inconsistent. Both rows of a pair share a group, so they share a fold.
- `fit_logistic(X, y, groups, C_grid, pca_k: int | None = None) -> Pipeline`: `StandardScaler → [PCA(k)] → LogisticRegression(class_weight="balanced", max_iter=2000)`. C is chosen by inner `StratifiedGroupKFold(min(5, n_groups))` on mean AUROC. If an inner fold has one class, its score is skipped, and the first best C wins.
- `b1_features(d) = [d, |d|]`. `b2_features(d, label_mass, reasoning_tokens, hit_limit, n_prompt_tokens, len_diff)` (7 columns).
- `pool_table(run) -> DataFrame` gives per-row (pair, run) data for kept pool pairs: `row, item_id, run, group_key, dataset, y, slot_run, d, label_mass, reasoning_tokens, hit_limit, n_prompt_tokens, len_diff, fold`. `slot_run` is the slot this run picked (`"first"`/`"second"`), used by the all-runs direction. `test_table(run)` is the same for JudgeBench, without `fold`.
- `run_train(cfg, run)`:
  - refuses when `budget_breaches` is non-empty (raises `targets.DropBudgetError` naming dataset and reason);
  - runs the OOF sweep over `positions × layers`, plus B1/B2 OOF;
  - refits a final probe on the whole pool at the primary position and layer;
  - writes `probes/oof_<pos>_<layer>.parquet`, `probes/fold_<k>_<pos>_<layer>.joblib`, `probes/final_<pos>_<layer>.joblib`, `probes/sweep.json`.

- [ ] **Step 1: Write failing tests:**
  - `test_auroc_one_class_nan`: `auroc([0.1, 0.2], [0, 0])` is NaN (Review Focus 4).
  - `test_folds_keep_pairs_and_spread_positives`: no `group_key` appears in two folds, and every fold has ≥ 1 positive when ≥ 5 positive pairs exist.
  - `test_logistic_recovers_planted_direction`: synthetic X (d = 64, n = 400, 10% positives along a planted direction) gives OOF AUROC > 0.8. Shuffled y gives AUROC within 0.5 ± 0.1.
  - `test_inner_cv_no_twin_leak`: the chosen C is the same as with `GridSearchCV(..., cv=StratifiedGroupKFold)` on the same groups.
  - `test_train_refuses_budget_breach(tmp_path)`: a synthetic run folder with a breach raises `DropBudgetError` mentioning the dataset.
  - Update the conftest synthetic run fixture to the v2 schema (`logits` with `setting`, `targets` with `y1, y2, slot`, `role`).
- [ ] **Step 2: Run** `pytest tests/test_probe.py tests/test_metrics.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement.** Delete the ridge code, `_alpha_path_predictions`, `average_runs`, `flag_metrics` and the Spearman/R² tertile code.
- [ ] **Step 4: Run** the same tests. Expected: PASS.
- [ ] **Step 5: Commit** `feat: logistic position-driven probe, output baselines and layer sweep`.

### Task 12: Gate on JudgeBench and generalization

**Files:** `positional_probe/probe.py`, `tests/test_probe.py`

**Interfaces:**
- `gate(score_probe, score_b1, score_b2, y, groups, n_boot, gen) -> GateResult(passed: bool, vs_b1: BootResult, vs_b2: BootResult)`, using `auroc` as the metric. It passes iff both `lo > 0`.
- `run_gate_and_generalization(cfg, run)`:
  - The gate on `test_table` uses the final primary probe and B1/B2 fit on the whole pool. It writes `probes/gate.json` with the pool OOF comparison as report-only.
  - Leave-one-source-out: train on the pool minus one `dataset`, test on it (AUROC, PR-AUC, positive count; NaN when the held-out source has no positives).
  - JudgeBench AUROC is reported per `meta_split` (`gpt`, `claude`).

- [ ] **Step 1: Failing tests:** `test_gate_passes_only_when_both_lower_bounds_positive`, using synthetic scores where the probe beats B1 but not B2, so `passed is False`. `test_loso_zero_positive_source_nan`.
- [ ] **Step 2–4:** Run `pytest tests/test_probe.py -v`, implement, pass.
- [ ] **Step 5: Commit** `feat: JudgeBench gate and leave-one-source-out generalization`.

### Task 13: Diagnostics

**Files:** `positional_probe/diagnostics.py` (create), `tests/test_diagnostics.py`

**Interfaces** (all at the primary position and layer, written to `probes/diagnostics.json`):
- `matched_auroc(score, y, abs_c, dataset, gen) -> dict`: AUROC within |c| tertiles, plus AUROC on a sample where each positive is paired with its nearest-|c| negative in the same `dataset` (without replacement, `rng(cfg, MATCH)`).
- `shuffled_control(...)`: permute `y` across groups, with both rows of a pair permuted together, then refit OOF.
- `length_only(...)`: logistic on `[len_first, len_second, len_diff, n_prompt_tokens]`.
- `learning_curve(cfg, run) -> DataFrame` with columns `frac, n_pos_rows, pool_oof_auroc, judgebench_auroc`. For each `frac` in `curve_fracs`, subsample `group_key`s (`rng(cfg, LEARNING_CURVE)`), keep the original folds, rerun OOF on the subsample, and refit on it for JudgeBench.
- `pca_probe(cfg, run) -> DataFrame` with columns `k, pool_oof_auroc, judgebench_auroc`, using `fit_logistic(..., pca_k=k)`.
- `eps_sensitivity` from Task 8.
- `run_train` calls `run_diagnostics(cfg, run)` after the gate.

- [ ] **Step 1: Failing tests:**
  - `test_matched_sample_balanced`: the matched sample has equal positives and negatives per dataset.
  - `test_learning_curve_monotone_n`: `n_pos_rows` is non-decreasing in `frac`, and `frac == 1.0` reproduces the full OOF AUROC.
  - `test_pca_fit_inside_fold`: PCA is fit on training rows only (assert `pipe[1].n_samples_` equals the train size).
- [ ] **Step 2–4:** Run `pytest tests/test_diagnostics.py -v`, implement, pass.
- [ ] **Step 5: Commit** `feat: matched, shuffled, length, learning-curve and PCA diagnostics`.

### Checkpoint B (owner): 3B phases 1–2 end to end

- [ ] Run `python -m positional_probe generate configs/llama32_3b_v2.yaml`, then `extract` and `train` with the same config, then `report runs/llama32_3b_v2/`. Share the report sections for data, probe, gate and diagnostics. These are debug results only (§9).

---

## Phase 3: steering

### Task 14: Directions, slot probe, push sign

**Files:** `positional_probe/steer.py`, `tests/test_steer.py`

**Interfaces:**
- `slot_contrast(X, slot) -> np.ndarray`: mean of rows with `slot == "primacy"` minus mean of rows with `"recency"`, unit length (positive rows only). It raises `InsufficientSlotData` if either group has fewer than `min_n` rows (parameter, from `steer.slot_min`).
- `all_runs_slot_direction(X, slot_run) -> np.ndarray`: mean of `"first"` rows minus mean of `"second"` rows, unit length.
- `logistic_direction(pipe) -> np.ndarray`: `coef / scaler.scale_`, unit length (replaces `ridge_direction`).
- `random_directions(d, n, gen)`: unchanged.
- `projection_std`: unchanged.
- `bias_sidedness(slots: Series, threshold) -> str` returns `"primacy"`, `"recency"` or `"two-sided"`, computed once on all pool positives.
- `fit_slot_probe(X_pos, slot_pos, groups, C_grid) -> Pipeline` (logistic, positives only). It is used only when two-sided.
- `push_sign(sidedness, slot_proba_primacy: float | None) -> int`. `"primacy"` gives −1 and `"recency"` gives +1. Two-sided gives −1 if `slot_proba_primacy > 0.5`, else +1. This applies to the slot direction; detection and random directions always use −1.
- `delta_vector(mode, alpha, s, u, sign, p_hat=None) -> np.ndarray`. Fixed is `alpha * s * sign * u`. Gated is `alpha * s * p_hat * sign * u`, where `p_hat` ∈ [0, 1] is required for gated. The delta is **added** to the residual stream.
- `direction_cosines(dirs: dict[str, np.ndarray]) -> dict[str, float]`.

- [ ] **Step 1: Failing tests:**
  - `test_slot_contrast_sign`: planted "first-slot" offset in primacy rows gives cosine with the plant > 0.9.
  - `test_slot_contrast_insufficient`: 29 recency rows with `min_n=30` raises.
  - `test_push_sign_table`: the three sidedness cases and the two-sided threshold.
  - `test_gated_needs_p_hat` and `test_delta_zero_alpha` (zero vector).
- [ ] **Step 2–4:** Run `pytest tests/test_steer.py -v`, implement, pass. Delete `PrefixCache`, `mean_diff_direction` and `ridge_direction`.
- [ ] **Step 5: Commit** `feat: slot-contrast steering direction, slot probe and push sign`.

### Task 15: Steering hooks during generation and readout

**Files:** `positional_probe/steer.py`, `positional_probe/generate.py`, `positional_probe/extract.py`, `tests/test_steer.py`

**Interfaces:**
- `steer_hook(model, layer: int, deltas: torch.Tensor, start: torch.Tensor | None) -> contextmanager` registers a forward hook on `get_layers(model)[layer]` that adds `deltas[b]` (shape [B, D]) to the hidden state:
  - **Prefill** (sequence length > 1, `start is None`): add to position −1 only, which is the last prompt token under left padding.
  - **Decode step** (sequence length 1): add to every row.
  - **Teacher-forced readout pass** (`start` given): add to positions `≥ start[b]`, where `start[b]` is the padded index of the last prompt token.
- `generate_hf(..., hook_factory=lambda idx: steer_hook(model, L, deltas[idx], None))` and `extract_batch(..., hook_factory=lambda idx: steer_hook(model, L, deltas[idx], pre_idx))` use the seams from Tasks 4 and 7.

- [ ] **Step 1: Failing tests** (`network`, tiny model):
  - `test_alpha_zero_reproduces_generation_and_logits`: zero deltas give the same text and readout logits as unhooked (exact for float32).
  - `test_hook_positions`: with a delta that is non-zero in one coordinate, a captured layer output differs only at positions ≥ `start` during the readout pass, and only at the last prefill position during prefill.
  - `test_hook_removed_after_exception`: the hook is removed after an exception inside the context.
- [ ] **Step 2–4:** Run `pytest tests/test_steer.py -v`, implement, pass.
- [ ] **Step 5: Commit** `feat: per-row steering hooks for generation and readout`.

### Task 16: Steering sweep and selection

**Files:** `positional_probe/sweep.py`, `tests/test_sweep.py`

**Interfaces:**
- `steering_sets(pool_targets, test_targets, cfg) -> dict[str, list[str]]` returns item ids for `"selection"` (150 from kept pool pairs in `selection_folds`), `"report_pool"` (300 from `reporting_folds`) and `"report_test"` (all kept JudgeBench), using `rng(cfg, STEER_SETS)`. The near-tie filter uses unsteered c, so sets are fixed before steering (§8.5).
- `Setting(direction: str, seed: int, mode: str, layer: int, alpha: float)` and `setting_id(s) -> str`. `plan_settings(gate_passed, layers, cfg) -> list[Setting]` covers slot (fixed, gated), detection (fixed, gated) and random seeds 0 and 1 (fixed) over `layers × alphas[1:]`. When the gate fails: slot fixed plus randoms only (§8.2).
- `item_directions(cfg, run, item_id) -> dict`: for pool items, directions, `s`, slot probe and P̂ come from that item's outer fold; for JudgeBench, from the whole pool. The slot contrast falls back to `all_runs_slot_direction` on `InsufficientSlotData` and records `fallback=True`.
- `run_steer(cfg, run, shard=None)`:
  1. HF unsteered baseline (`setting="hf-unsteered"`) for all three sets.
  2. Selection-set generations for every setting.
  3. `select_settings(...)`.
  4. Reporting-set generations at each selected (direction, mode) only.
  - Each (item, setting) generates both orders, then the readout pass with the same hook. Results go to `steering/results*.parquet` with columns `item_id, run, set, setting_id, direction, seed, mode, layer, alpha, logit_x, logit_y, label_mass, reasoning_tokens, hit_limit, written_agrees, fallback`. Writes are atomic per chunk and resume skips existing chunks; shard by item with `--gpus`. With `--gpus N`, the stage runs in two worker rounds: round 1 covers steps 1–2, then it merges and runs `select_settings` in the main process; round 2 covers step 4. Chunks live under `shards/steer-select/` and `shards/steer-report/`.
- `select_settings(results, targets, items, cfg) -> dict` maps `(direction, seed, mode)` to the chosen `(layer, alpha)` maximizing PC on the selection set, subject to the four §8.4 constraints versus `hf-unsteered`. If no setting passes, the result is `None`, which is reported as infeasible. `best_random` is the random seed with the highest selection objective.

- [ ] **Step 1: Failing tests** (synthetic results, CPU):
  - `test_sets_disjoint_and_sized`: the sets are disjoint; selection comes only from folds {0, 1}; sizes are 150 and 300, or all available if fewer.
  - `test_plan_full_grid_count`: gate passed with 3 layers gives `6 * 3 * 4 == 72` settings; gate failed gives `3 * 3 * 4`.
  - `test_selection_respects_constraints`: the best-PC setting with `hit_limit` rate +15 pp is rejected and the next one is chosen.
  - `test_best_random_from_selection_set`.
  - `test_resume_skips_done_chunks`: keep the existing v1 behaviour, adapted.
- [ ] **Step 2–4:** Run `pytest tests/test_sweep.py -v`, implement, pass.
- [ ] **Step 5: Commit** `feat: generation-based steering sweep with constrained selection`.

### Task 17: Evaluate

**Files:** `positional_probe/evaluate.py`, `positional_probe/metrics.py`, `tests/test_evaluate.py`

**Interfaces:**
- `steering_metrics(rows, targets, items) -> dict` returns `pc, positive_rate, pf, pf_cond, accuracy, ceiling_accuracy, label_mass, mean_reasoning_tokens, hit_limit_rate, written_agreement, n_pairs`. `positive_rate` relabels steered logits with the §6 rule, using the reference sign(c) from **unsteered** logits. `accuracy` skips pairs with no gold.
- `paired_bootstrap(metric, rows_a, rows_b, n_boot, gen) -> BootResult` resamples pairs.
- `success_verdict(steered, unsteered, best_random, boot) -> dict` produces `pc_up, positive_down, beats_random_pc, beats_random_pos, noninferior, label_mass_ok, reasoning_ok, success`. `success` is judged on `report_pool`; `report_test` is reported alongside without the accuracy requirement.
- `run_evaluate(cfg, run)`:
  - writes `evaluate/table.parquet` and `evaluate/verdicts.json`;
  - computes the sampled check from `sampled-*` logits: `rs` (Shi et al., off-format counts as its own choice) and the share of greedy-positive pairs that also flip by majority;
  - computes the vLLM vs HF agreement rate on the steering sets when `generate.engine == "vllm"`.

- [ ] **Step 1: Failing tests:**
  - `test_positive_rate_uses_unsteered_reference`: a steered flip that changes sign(c) still counts against the unsteered reference.
  - `test_success_requires_all`: each failing criterion alone makes `success` False.
  - `test_rs_hand_example`: choices `[[X, X, Y], [X, X, X]]` give RS `(2/3 + 1) / 2`.
  - `test_agreement_only_for_vllm`.
- [ ] **Step 2–4:** Run `pytest tests/test_evaluate.py tests/test_metrics.py -v`, implement, pass.
- [ ] **Step 5: Commit** `feat: v2 steering metrics, success verdicts, sampled check`.

### Task 18: Report v2

**Files:** `positional_probe/report.py`, `tests/test_report.py`

**Interfaces:** `build_report(run_path) -> Path` with sections:
1. Data and drops per source, including the kept-vs-dropped comparison and budget status.
2. Labels and yield (positives, slot split, ε sensitivity).
3. Sampled check.
4. Probe sweep (AUROC by layer × position, figure `figures/auroc_sweep.png`).
5. Gate.
6. Diagnostics (matched, shuffled, length, learning curve figure, PCA).
7. Generalization (LOSO, gpt/claude).
8. Steering (direction cosines, fallback flag, settings table, α curves, verdicts, **EXPLORATORY** banner when the gate failed).

Every section skips gracefully when its file is absent (v1 behaviour).

- [ ] **Step 1: Failing tests** on the synthetic run fixture:
  - `test_report_sections_present`.
  - `test_report_exploratory_banner_on_gate_fail`.
  - `test_report_budget_warning`: a breach shows the dataset and reason.
  - `test_report_without_steering`: no steering files still builds.
- [ ] **Step 2–4:** Run `pytest tests/test_report.py -v`, implement, pass. Remove the v1-only figures (`p_hist`, `p_vs_abs_c`, flags).
- [ ] **Step 5: Commit** `feat: v2 report`.

### Task 19: CLI, notebook, README, end-to-end smoke

**Files:** `positional_probe/cli.py`, `notebooks/02_judge_position_bias.ipynb`, `README.md`, `tests/test_cli.py`, `tests/test_notebook.py`

**Interfaces:**
- `STAGES` = `generate, extract, train, steer, evaluate`.
- Commands: `run` (with `--stop-after <stage>`), each stage, `generate-vllm`, `yield-check`, `report`, hidden `_worker`.
- New flags: `--gpus N` and `--engine {hf,vllm}` (override of `generate.engine`).
- The `DropBudgetError` and `ShardError` messages are printed cleanly with exit code 1, like the existing errors.
- The notebook calls the same stage functions in order and installs `.[dev]`; vLLM is not used in the notebook.

- [ ] **Step 1: Failing tests:**
  - `test_run_end_to_end_tiny(tmp_path)` (`network`): `run configs/tiny_test.yaml` completes all stages and writes `report.md` with the steering section.
  - `test_generate_vllm_requires_engine`: errors when the config engine is `hf`.
  - `test_stop_after_train`.
  - The existing stale-run and stage-order tests are adapted to the new stage names.
- [ ] **Step 2–4:** Run `pytest -v -m "not gpu"`, implement, pass. Update the README usage and the run-folder layout (§11).
- [ ] **Step 5: Commit** `feat: v2 CLI, notebook and README`.

### Checkpoint C (owner): real run

- [ ] Run the 8B yield check on RunPod: `yield-check configs/llama31_8b_v2.yaml --engine vllm --gpus 4`. Share `yield.md`, and stop if it exits 2.
- [ ] Run the 8B full run: `generate-vllm --gpus 4`, then `run configs/llama31_8b_v2.yaml --gpus 4 --engine vllm`. Share `report.md`.
