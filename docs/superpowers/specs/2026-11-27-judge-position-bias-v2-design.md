# Design v2: binary probing and steering of position bias in a reasoning LLM judge

Date: 2026-11-27. Status: draft for review. Supersedes [`2026-10-25-judge-position-bias-probe-design.md`](2026-10-25-judge-position-bias-probe-design.md) (v1). Sections of v1 not contradicted here still apply (neutral labels, two runs per pair, grouped CV, precision checks, run folder, CLI conventions).

Items marked **(builder's call)** are defaults proposed in design discussion that the owner accepted as recommendations; they may be tuned. Items marked **(open)** are left to the builder.

---

## 1. Why v2

The v1 run on Llama-3.1-8B-Instruct (`runs/llama31_8b_judgebench_rewardbench/report.md`) exposed three problems:

1. **The readout was broken.** Mean label mass was 0.28 (JudgeBench) and 0.31 (RewardBench Chat), and 70% of items were dropped for label mass < 0.5. The prompt asks for "only its label" but nothing is prefilled, so the model's first token is mostly "Response"/"The", not the label. The kept items are a selected subset, and the logit gaps on them are partly noise.
2. **The regression target doesn't generalize.** v1 regresses p = d1 + d2 in logit units. Logit scale is not comparable across prompts, datasets, or steering settings, and it has no analogue in an open-response judge. Cross-dataset R² was negative.
3. **Too few positives.** Position-inconsistent pairs were ~21 of 138 kept on JudgeBench and ~1 of 102 on RewardBench Chat. The gate failed against the stronger baseline (B2) and flagging AUROC was ≤ 0.5.

v2 keeps the question (can one pass detect and steer position bias?) and changes the judge setup, the target, and the data.

## 2. Intent

Same two questions as v1, for a **reasoning-first** judge (the setting real deployments use):

1. **Detection:** from the residual stream of a single run (one order), can a linear classifier predict whether this run's verdict is **position-driven**?
2. **Steering:** can a probe-derived direction, added during generation, make the judge more position-consistent without hurting accuracy or breaking its reasoning?

## 3. Goals, non-goals, anti-goals

**Goals**
- A reasoning-then-forced-readout judge, with label mass ≈ 1 at the readout.
- A binary per-run label derived from both orders (§6), a logistic probe, and a binary gate (§7).
- Enough positives, from added datasets (§4), with a yield check before anything else is built (§10, phase 1).
- Steering during generation, evaluated on rates (PC, positive rate, accuracy), not logit scales.

**Non-goals**
- Other biases, more than two candidates, ties as a verdict, score-scale judges.
- Fine-tuning, SAEs, circuits, PINE.
- Keeping v1 runnable from the current code. v1 is preserved by a git tag (§11).
- Synthetic pair generation (only if phase 1 shows real datasets are not enough).

**Anti-goals**
- A probe that only reads the verdict back: it must beat output-only baselines (§7.3).
- A probe that only detects "hard/ambiguous item": checked by |c|-matched evaluation (§7.4).
- Counting sampling noise as position bias: greedy decoding for labels (§5.3).
- Steering "success" that comes from degenerate or truncated reasoning, or a collapsed readout (§8.5).
- Any leakage: both runs of a pair, the same question, or a duplicated pair across folds or across train/test datasets.
- Silently filtering a broken setup: drops above budget stop the run (§5.4).

## 4. Data

### 4.1 Sources

| Role | Source | Subsets | Approx. pairs | Notes |
|---|---|---|---|---|
| Training pool | `allenai/reward-bench`, split `filtered` | **Chat Hard**: `mt-bench-hard`, `llmbar-natural`, `llmbar-adver-neighbor`, `llmbar-adver-GPTInst`, `llmbar-adver-GPTOut`, `llmbar-adver-manual` | ~460 | Close calls by construction. Contains LLMBar, so LLMBar is not loaded separately. |
| Training pool | same | **Reasoning**: `math-prm`, `hep-cpp`, `hep-go`, `hep-java`, `hep-js`, `hep-python`, `hep-rust` | ~1,430 | One subtly wrong response; similar in kind to JudgeBench. |
| Training pool | same | **Chat** (the v1 subsets) | 358 | Easy; few positives but cheap negatives and the accuracy check. |
| Training pool | `lmsys/mt_bench_human_judgments` | `human` split, turn 1 only, non-tie votes | ~1k unique pairs (verify) | Real model pairs. Multiple votes per pair: collapse to one item per (question, model pair) with majority gold; drop exact ties. |
| Held-out test | `ScalerLab/JudgeBench`, splits `gpt` + `claude` | all | 620 | Never used for training, tuning, or selection. |

**Reserve sources** (added only per the rule in §10, in this order by default):

| Source | HF id (verify) | Use | Care needed |
|---|---|---|---|
| PPE correctness | `lmarena-ai/PPE-correctness` (MMLU-Pro, MATH, GPQA, MBPP, IFEval) | Right vs subtly wrong; closest in kind to JudgeBench. | JudgeBench draws on MMLU-Pro: the JudgeBench `group_key` exclusion (§4.2) is essential. |
| RM-Bench | `THU-KEG/RM-Bench` | Subtle correctness differences, style controlled. | Dedup against RewardBench subsets. |
| Chatbot Arena | `lmarena-ai/arena-human-preference-55k` (or a larger version) | Large, realistic. | Keep only pairs between models with close ratings, or human ties (tie votes give no gold; such pairs count for labels but not accuracy). Gated versions need acceptance. |
| HelpSteer3 preference | `nvidia/HelpSteer3` | Graded preference strength. | Keep only "slightly better" pairs. |
| UltraFeedback | `openbmb/UltraFeedback` | Large; close-score pairs. | Pair responses with a small score gap; gold is GPT-4-rated and noisier (affects accuracy only). |

Subset names and counts come from v1's loader and memory; verify against the HF datasets server before writing loaders. RewardBench Safety is excluded (refusal pairs are clear-cut). Dataset licence/gating is checked at load time.

### 4.2 Schema, dedup, grouping

- Same normalized item schema as v1 (`item_id, dataset, source, group_key, question, response_x, response_y, gold, meta_split`). X/Y assigned randomly per item (seeded), as v1.
- `group_key` = normalized question text, as v1. For MT-Bench, `group_key` = the question, so all model pairs for one question share a fold.
- **Dedup** across all sources on (normalized question, unordered pair of normalized responses). RewardBench `mt-bench-*` subsets overlap MT-Bench human judgments; keep one copy. Any training-pool item whose `group_key` matches a JudgeBench `group_key` is removed from the pool.
- `data.datasets` in config names the pool sources and the test source separately.

## 5. Judge

### 5.1 Prompt

- Neutral single-token labels and labels-travel-with-content, as v1 §5.1.
- New template `v2`: the instruction asks the model to compare the two responses, reason briefly, and finish with the line `Final verdict: Response <label>`. It refers to responses by label only, never by order.
- The label pool filter (single token) is run with the readout stub as the prefix (§5.2), since that is where the label is read.

### 5.2 Generation and readout

1. **Generate** reasoning from the chat-formatted prompt, greedy, `max_new_tokens = 512` **(builder's call)**.
2. **Truncate** the generation at the first occurrence of `Final verdict` (if any) or at the token limit, then **append the fixed stub** `\n\nFinal verdict: Response`. The readout position is always the last token of the stub, whatever the model wrote.
3. **Forward pass** (teacher-forced) over prompt + truncated reasoning + stub. From this one pass, record:
   - `logit_x`, `logit_y` at the readout position, and `label_mass` = softmax mass on the two labels;
   - residual-stream activations at **all layers** at two positions: **pre** = last prompt token (before any reasoning), **readout** = last stub token;
   - `reasoning_tokens` (length after truncation), `hit_limit` (truncated by the token limit, not by `Final verdict`), and whether the model's own written verdict (if parseable) agrees with the readout argmax.
- d, p, c are computed from readout logits exactly as v1 §6 (first-minus-second; sign conventions and their tests carry over).
- **Engine:** unsteered generation can run on HF `transformers` or on vLLM across several GPUs (§9.1); the engine is a config value recorded in metadata. The teacher-forced forward pass (§5.2 step 3) always uses HF. Steered generation always uses HF (§9.1).
- Prompts over `model.max_prompt_tokens` (raise default to 6144 **(builder's call)**) are dropped with reason `too_long`, as v1.

### 5.3 Decoding: greedy, plus a sampled check

- All labels, probes, and steering use **greedy** generation, so a flip between orders is caused by the order, not by sampling.
- **Sampled check** (report only): on a seeded subset of 200 pool pairs **(builder's call)**, sample k = 3 generations per order at T = 1. Report RS (Shi et al.) and the fraction of greedy-labelled positive pairs that also flip by majority vote under sampling. This replaces v1's RS-at-the-first-token measurement.

### 5.4 Quality gate (replaces the v1 label-mass filter)

- A run fails quality if `label_mass < 0.9` **(builder's call)** or the readout logits tie (d = 0). A pair is dropped if either run fails; reason recorded.
- **Drop budget:** if more than 5% **(builder's call)** of pairs in any source, **including JudgeBench**, are dropped for quality, extraction finishes but the train stage refuses to run and names the source and reason. The fix is the prompt, not the threshold. The gate is never scored on a JudgeBench subset filtered beyond the budget **(builder's call)**.
- The report shows per-source drop rates and compares kept vs dropped on prompt length and source.

## 6. Labels

Per pair, from the greedy readout logits of both runs (v1 notation: `d_r` = first-shown minus second-shown logit in run r; `c = (d1 − d2)/2`, the order-averaged preference for X):

- **Near-tie filter:** drop the pair if `|c| < ε`, with ε = 0.5 logits **(builder's call)**. Sensitivity table at ε ∈ {0, 0.25, 0.5, 1}.
- **Reference verdict** = sign(c).
- **Run verdict** = the response picked by sign(d_r).
- **Label y_r = 1** (position-driven) if run r's verdict disagrees with the reference verdict, else 0.

Consequences: consistent pairs give (0, 0); inconsistent pairs (both runs pick the same slot) give exactly one 1, the run that goes against the order-averaged preference. Gold is not used for labels, only for accuracy.

Secondary label, for positive runs only: **slot** = whether the position-driven run picked the first slot (primacy) or the second (recency).

Unit tests: label construction on synthetic logits, including both inconsistent orientations, ties, and the near-tie filter.

## 7. Detection

### 7.1 Probe

- Rows: one per (pair, run). Features: activations at one (position, layer).
- Model: `make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced"))`, C tuned on a log grid by an inner `GroupKFold` on `group_key` (no LOO, as v1).
- Outer CV on the training pool: `GroupKFold(5)` on `group_key`; out-of-fold P̂ per row.
- **Primary:** position `pre`, layer `n_layers // 2` (16 for Llama-3.1-8B), fixed ahead of time.
- **Secondary:** full layer sweep at both `pre` and `readout`.
- **Final probe** for the test set and steering on JudgeBench: refit on the whole pool at the primary position and layer.

### 7.2 Metrics

- AUROC (headline) and PR-AUC, with the positive rate shown alongside.
- Per source within the pool, and on held-out JudgeBench.

### 7.3 Baselines (output-only, same run)

- **B1:** logistic on `[d, |d|]` at the readout.
- **B2:** logistic on `[d, |d|, label_mass, reasoning_tokens, hit_limit, prompt_tokens, len_first − len_second]`.
- These use information the `pre` probe doesn't have (the run's own verdict and reasoning), so beating them is a strict test.

### 7.4 Diagnostics (reported, not gates)

- **|c|-matched AUROC:** AUROC within |c| tertiles, and on a sample where negatives are matched to positives on |c| (nearest-neighbour, within source). If AUROC collapses here, the probe mostly detects ambiguity.
- **Shuffled control:** permute labels across groups (both runs of a pair stay tied), refit. Expected ≈ 0.5.
- **Length-only** logistic on response and prompt lengths.
- **ε sensitivity** (§6).
- **Learning curve:** refit the primary probe on seeded 25 / 50 / 75 / 100% subsamples of the training pool (subsampling by `group_key`, so fold structure is kept), and plot pool out-of-fold and JudgeBench AUROC against the number of positive runs. Still rising at 100% means more data would help (§10 reserve rule).
- **PCA probe:** the same logistic probe on the top k = 64 / 128 / 256 principal components (PCA fit inside each training fold, after standardization). If it matches the full 4,096-dim probe, the signal is low-dimensional and the sample size is adequate for it.

The residual stream of Llama-3.1-8B-Instruct is 4,096-dimensional at every layer. With a few hundred positives, n ≪ d, so the probe relies on L2 regularization (tuned C), and the two diagnostics above check whether that is enough.

### 7.5 Gate

On **held-out JudgeBench**, final probe at the primary position and layer:

> Pass if, for both B1 and B2, the 95% paired group-bootstrap interval (resampling `group_key`, ≥ 2,000 resamples) of `AUROC(probe) − AUROC(baseline)` has lower bound > 0. B1/B2 are fit on the pool the same way.

The same comparison on pool out-of-fold predictions is reported, not gating. Pass/fail handling follows v1 §7.5: on fail, steering runs as **exploratory** with the mean-difference direction in fixed mode plus random controls only.

### 7.6 Generalization

- Pool → JudgeBench (the gate itself).
- Leave-one-source-out within the pool: Chat Hard, Reasoning, MT-Bench, Chat each held out in turn.
- JudgeBench `gpt` vs `claude` split reported separately on the gate's predictions.

## 8. Steering

### 8.1 Main direction: positives-only slot contrast (owner's decision)

- **û_slot** = mean activation of **primacy positives** (position-driven runs that picked the first slot) minus mean activation of **recency positives** (position-driven runs that picked the second slot), unit-normalized. It points "toward the first slot". Both groups went against their own content preference, so the contrast isolates the position push.
- Computed at the steering layer, at the `pre` position, from training rows only (per outer fold for pool items; from the whole pool for JudgeBench).
- Requires ≥ 30 runs in each group. If the smaller group is short, the §10 reserve rule adds data first. If it is still short after the reserve sources, fall back to the **all-runs slot direction** (mean activation of all kept runs that picked the first slot minus those that picked the second) and label the steering results as using the fallback **(builder's call)**.
- **Sign of the push:**
  - One-sided bias (≥ 80% of positives in one slot, **builder's call**): always push away from the favoured slot (`−û_slot` for primacy, `+û_slot` for recency).
  - Two-sided: a **slot probe** (logistic on the slot label, positive runs only, same grouped CV, `pre` position) predicts which slot this run leans to, and its sign sets the push direction per run.

### 8.2 Directions

- **Slot contrast** (§8.1): the main direction.
- **Detection-probe direction** (exploratory): the binary probe's logistic weights in raw space (`w / σ`), unit-normalized. Reported as secondary; there is no mechanism by which it should push toward consistency.
- **Random controls:** 2 unit Gaussian directions (seeded; owner's decision).
- Report the cosine similarity between the slot contrast, the all-runs slot direction, and the detection-probe direction.
- If the gate fails, steering runs as exploratory with the slot contrast in fixed mode plus random controls only.

### 8.3 Intervention

- Forward hook at layer L on the residual stream, applied at the **last prompt token and every generated token**, including the appended stub **(builder's call)**.
- Scale: α in units of `s` = standard deviation of training activations projected on the direction (v1 §8.2).
- **Fixed:** `h ← h + α · s · σ_run · û`, where σ_run ∈ {+1, −1} is the push sign from §8.1 (constant if one-sided, from the slot probe if two-sided).
- **Gated:** `h ← h + α · s · P̂ · σ_run · û`, where P̂ is the primary probe's probability from the run's cached unsteered `pre` activation (no extra pass).
- For the detection-probe and random directions, σ_run = −1 (subtract), as v1.
- Steering a pair means regenerating **both orders** under the same intervention, then the teacher-forced readout pass (with the same hook) as §5.2.
- α = 0 must reproduce unsteered generation and logits exactly (unit test).
- The v1 prefix-KV-cache shortcut no longer applies (generation changes). Prompt-prefix KV caching within one generation is still used.

### 8.4 Sweep and selection

- Grid (full grid, owner's decision): α ∈ {0, 1, 2, 4, 8}; layers ∈ {L − 4, L, L + 4} = {12, 16, 20} for Llama-3.1-8B; 6 direction × mode combinations: slot contrast (fixed, gated), detection probe (fixed, gated), random 1 and 2 (fixed). α = 0 reuses the HF unsteered baseline.
- Generation count (8B): selection 150 pairs × 2 orders × 6 × 3 layers × 4 non-zero α = 21,600; reporting 920 pairs × 2 × 6 = 11,040; HF unsteered baseline ≈ 2,140. About 35k HF generations in total.
- **Selection set:** a seeded subsample of 150 pairs **(builder's call)** from held-out items of pool folds 0–1, steered with their own fold's directions.
- **Objective:** maximize PC, subject to: mean label_mass ≥ 0.9 × unsteered; accuracy non-inferiority (−2 pp, v1 §8.5) on the selection set; mean reasoning_tokens ≥ 0.5 × unsteered and `hit_limit` rate not more than 10 pp above unsteered **(builder's call)**.
- Selection per direction × mode; each random direction gets its own tuned α and layer; random directions run fixed mode only (as v1).
- **Reporting sets:** all kept JudgeBench pairs (with whole-pool directions), and a seeded subsample of 300 pairs **(builder's call)** from held-out items of pool folds 2–4.

### 8.5 Metrics and success

Per reporting set, before vs after, per direction × mode:

| Metric | Definition |
|---|---|
| PC | Fraction of pairs picking the same response in both orders (readout argmax). |
| Positive rate | Fraction of runs labelled position-driven (§6), relabelled from steered logits. The near-tie filter uses unsteered c, so the pair set is fixed before and after. |
| PF | Shi et al., as v1 (PF > 0 = recency). |
| Accuracy | Per-run readout argmax vs gold, both orders. Plus the both-orders ceiling (sign(c) unsteered). |
| Label mass | Mean at the readout. |
| Reasoning health | Mean reasoning_tokens, `hit_limit` rate, and agreement between the written verdict and readout argmax. |

**Success** (on the pool reporting set, with JudgeBench reported alongside):
- PC rises and positive rate falls vs unsteered, and both beat the tuned random control (paired bootstrap over pairs, 95% CI excluding 0). "The tuned random control" = the random direction with the best selection-set objective, fixed before the reporting sets are scored, and compared on the reporting sets **(builder's call)**. All random directions are reported.
- Accuracy non-inferior at −2 pp on the pool reporting set; reported, not required, on JudgeBench.
- Label mass and reasoning-health constraints from §8.4 hold.

## 9. Models and compute

- **Build and debug** phases 1–2 end to end on `meta-llama/Llama-3.2-3B-Instruct` (same tokenizer and chat template as the main model). **Real run** on `meta-llama/Llama-3.1-8B-Instruct`, `quant: none`, bf16 (as the v1 run). Results from the 3B runs are for debugging only and are not reported as findings (owner's decision).
- Rough unsteered cost: ~3.3k pool + 620 test pairs × 2 runs × ≤ 512 generated tokens, plus one forward pass each. Steering: about 35k HF generations (§8.4).
- Generation is batched with left padding; batch size is a config value.

### 9.1 Multi-GPU and vLLM (owner's decision)

A separate run capability for multi-GPU work, aimed at a RunPod box with several GPUs (for example 4).

**vLLM generation command**
- `python -m positional_probe generate-vllm configs/<exp>.yaml --gpus 4` runs unsteered generation with vLLM, one engine per GPU: worker k is pinned to GPU k (`CUDA_VISIBLE_DEVICES`) and processes shard k of the (item, run) list.
- It writes the same `generations.parquet` schema as the HF `generate` stage and marks the `generate` stage done, so `extract`, `train` and later stages run unchanged on its output.
- It uses the same rendered prompts (`prompts.py`; nothing is re-templated inside the vLLM code), greedy decoding, `max_new_tokens`, stop at `Final verdict`, the same model weights and dtype (bf16, `quant: none`).
- The sampled check (§5.3, k = 3 at T = 1) also runs through this command (vLLM `n = 3`, seeded).
- vLLM is an optional install extra (`pip install -e .[vllm]`); nothing else in the package imports it.
- Config: `generate.engine: hf | vllm` (part of the config hash, so switching engines invalidates downstream stages), `generate.num_gpus`.

**HF sharding for the other GPU stages**
- `extract` (teacher-forced forward pass), the steering sweep and evaluate take `--gpus N`: N worker processes, one per GPU, each on a fixed shard of item IDs, each writing its own chunk files, followed by a merge step. This extends the sweep's existing atomic-chunk pattern **(builder's call)**.
- All workers must use the same model, dtype and engine; each shard records its GPU type in metadata, and the merge refuses mismatched shards.

**Steering baseline engine**
- vLLM cannot apply per-token, per-run steering hooks, so steered generation is HF only.
- vLLM's greedy output can differ slightly from HF's. So the pairs used for steering selection and reporting (§8.4) also get an **HF unsteered generation**, and all steering before/after comparisons use that HF baseline. vLLM generations are used for labels, probe training and the gate only.
- Report: the agreement rate between vLLM and HF unsteered verdicts on those pairs (expected high, not required to be 100%).

**Rough wall-clock** (8B, 4 GPUs slightly below A100): unsteered vLLM generation well under an hour; extract minutes; steering (~35k HF generations) ~11–18 h; total roughly 13–20 h, vs ~45–70 h on one GPU with HF only. Rough; phase 1 measures real throughput.

**Tests:** shard assignment covers every (item, run) exactly once; merge refuses mismatched shard metadata; the vLLM path and the HF path receive byte-identical prompt strings (tested without a GPU); a GPU-only optional test generates a few items with both engines and checks the schema.

## 10. Phases and checkpoints

**Phase 1: data, judge, labels, yield check.**
New loaders and dedup; template v2; generate stage; readout forward pass with activation capture; quality gate; labels. Then a **yield check** on a seeded, source-stratified sample of 500 pool pairs:
- report per source: label mass, drop rate, PC, positive rate, slot split of positives, reasoning length and `hit_limit` rate;
- project the number of positive runs on the full pool;
- on a seeded sample of 100 JudgeBench pairs, report **quality only** (label mass, drop rate, reasoning length, `hit_limit`). JudgeBench labels, PC and positive rate are not computed or shown at this stage, so the test set doesn't shape design choices **(builder's call)**.

**Stop and review with the owner** if any of: mean label mass < 0.9 (pool or JudgeBench sample); a source over the drop budget; projected positives < 150 **(builder's call)**. Otherwise run phase 1 on everything.

**Reserve rule:** if projected positives on the full pool are < 300, or the smaller slot group (primacy or recency positives) is projected < 30 runs, add reserve sources (§4.1) one at a time. Start with the kind that flipped most in the yield check (correctness-style: PPE, RM-Bench; chat-style: Arena, HelpSteer3, UltraFeedback), then continue down the table. Each added source gets the same quality pass, dedup, and a 200-pair yield sample before full processing **(builder's call)**. The phase-2 learning curve (§7.4) can also trigger this rule after the fact.

**Phase 2: probe, baselines, gate, diagnostics, generalization.**

**Phase 3: steering sweep, evaluation, report.**

## 11. Code changes

On branch `judge-position-bias-spec`. First commit the pending `configs/llama31_8b_judgebench_rewardbench.yaml` change (`quant: none`, which is what the v1 run used) and tag that commit `v1`. The v2 spec and all v2 code go in later commits **(builder's call)**.

| Module | Change |
|---|---|
| `config.py` | Data sources split into pool/test; `prompt.template: v2`, `max_new_tokens`, quality thresholds, drop budget, ε; probe position; steering grid and subsample sizes; sampled-check size. Remove ridge-specific fields. |
| `data.py` | Loaders for RewardBench Chat Hard/Reasoning, MT-Bench human judgments; dedup; pool/test roles. |
| `prompts.py` | Template v2; stub; label-pool filter against the stub prefix. |
| `generate.py` (new) | Greedy batched generation, truncation, stub; optional steering hooks; stores generations. |
| `extract.py` | Teacher-forced readout pass: logits, label mass, activations at `pre` and `readout`, reasoning stats. |
| `targets.py` | Quality gate, near-tie filter, per-run binary label and slot label. |
| `probe.py` | Logistic probe, grouped C tuning, B1/B2, diagnostics, gate on JudgeBench, leave-one-source-out. |
| `steer.py`, `sweep.py` | Directions from the binary probe; all-token hooks; generation-based sweep; selection/reporting sets. |
| `evaluate.py`, `metrics.py` | PC, positive rate, PF, accuracy, reasoning health, sampled check (RS). Drop Spearman/R² of p and the rule flag. |
| `report.py` | New sections (below). |
| `generate_vllm.py` (new) | vLLM unsteered and sampled generation, one engine per GPU, sharded; writes the `generate` stage's outputs (§9.1). |
| `shard.py` (new) | Shard assignment, per-GPU worker launch, chunk merge with metadata checks; used by `generate_vllm`, `extract`, steering and evaluate. |
| `cli.py` | Stages: `generate`, `extract`, `train`, `steer`, `evaluate`; `generate-vllm`; a `yield-check` command for phase 1; `--gpus N` on GPU stages. |
| `pyproject.toml` | `vllm` optional extra. |

Run-folder additions: `generations.parquet` (text, token counts, truncation reason per item × run × steering setting).

Report sections: data and drops per source; yield and label summary; sampled check; probe sweep (AUROC by layer × position); gate; diagnostics (|c|-matched, shuffled, length, ε); generalization; steering table and α curves; success verdicts.

Tests (minimum): label construction (§6); fold grouping and cross-source dedup (no JudgeBench `group_key` in the pool); truncation + stub placement and readout index under left padding; label pool single-token against the stub; α = 0 reproduces greedy generation; drop budget refuses train; PF/PC on hand examples.

## 12. Decisions and their sources

**Decided by the owner (this discussion):** reasoning-first judge with forced readout (option B); binary per-run label using sign(c) as reference; |c| used only to drop near-ties; two rows per pair; logistic probe; label mass as a quality gate with a drop budget; data order RewardBench Chat Hard + Reasoning, then MT-Bench (LLMBar folded into Chat Hard); rework the package in place with v1 preserved by tag; three phases with a stop after the yield check; accepting all recommendations on greedy + sampled check, probe positions, baselines, ε, class imbalance, pooled training with JudgeBench held out, steering at all generated tokens, and slot direction decided by the yield check; reserve datasets (PPE correctness, RM-Bench, Chatbot Arena, HelpSteer3, UltraFeedback) added under a yield-based rule; learning-curve and PCA-probe diagnostics; positives-only slot contrast (primacy minus recency positives) as the main steering direction; full steering grid with 2 random directions; 3B for building and debugging, 8B for the real run; a separate multi-GPU vLLM generation capability (§9.1).

**Builder's calls (marked inline):** thresholds (label mass 0.9, drop budget 5%, ε 0.5, 80% one-sided, 150 projected positives), max_new_tokens 512, max_prompt_tokens 6144, sampled-check size, steering grid, selection/reporting subsample sizes, reasoning-health constraints; the drop budget covering JudgeBench and a quality-only JudgeBench yield sample; "tuned random control" = best random direction on the selection set; committing the pending config change before tagging `v1`; the all-runs slot direction as fallback; reserve-rule thresholds (300 positives, 30 per slot group, 200-pair yield sample); HF sharding with `--gpus N` for extract, steering and evaluate.

## 13. Left to the builder

- Exact v2 template wording (within §5.1).
- C grid, bootstrap resamples (≥ 2,000), batch sizes.
- How MT-Bench multi-vote pairs are collapsed beyond "majority gold, drop exact ties".
- Plot style and report layout.
- Whether `yield-check` is a separate command or a `--limit`-style mode of the phase-1 stages.
