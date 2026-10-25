# Design: probing and steering position bias in a pairwise LLM judge

Date: 2026-10-25. Status: draft for review.

Background reading: [`docs/research/llm-judge-bias-probing.md`](../../research/llm-judge-bias-probing.md) (literature, token/layer choice, confounds) and [`docs/open_questions.md`](../../open_questions.md) (earlier scratchpad, now largely superseded by this document).

Items marked **(builder's call)** were not decided with the project owner. They are defaults that can be changed. Items marked **(open)** are left to the builder.

---

## 1. Intent

An LLM judge comparing two responses often prefers whichever response is shown first (primacy) or second (recency), regardless of content. This project asks two questions about one open-weight judge model:

1. **Detection:** can a linear probe on the judge's residual stream predict *how position-biased this particular judgment is*, from a **single** forward pass in one order? If so, the probe works as a cheap flag at judging time.
2. **Steering:** can the probe's direction be subtracted from the residual stream to make the judge **more position-consistent from a single forward pass**, without hurting accuracy?

The practical payoff: today the standard fix for position bias is to run every pair in both orders and average, which doubles the cost. A probe-derived steering vector that gets close to that with one pass would be useful. Probing position bias in judges specifically has not been done in the work the research note surveyed, so this is novel.

Both parts are wanted. Detection comes first, and a gate (§7.5) decides whether steering proceeds as a main experiment or as an exploratory one.

## 2. Goals, non-goals, anti-goals

**Goals (v1)**
- A Python package that runs the full experiment from the command line, with each stage also runnable on its own.
- A Jupyter notebook that runs the same pipeline step by step with outputs inline, so it can be tried in Colab before renting a RunPod GPU.
- Detection results on JudgeBench (main) and RewardBench Chat (easier comparison), including the baselines and the gate.
- Steering results on held-out items with the metrics in §8.
- Cross-dataset generalization: JudgeBench ↔ RewardBench, and JudgeBench GPT split → Claude split.

**Non-goals (v1)**
- Other judge biases (verbosity, self-preference, authority, …).
- Chain-of-thought judges, score-scale judges, more than two candidates, ties.
- Fine-tuning, SAEs, mechanistic circuit analysis, architectural fixes such as PINE.
- Mean-pooled activations as features (they can be added later; response-end tokens are cached so the option stays open).
- Cross-judge-model probe transfer (replicating on a second model is a later step).

**Anti-goals (would be a failure even if the code runs)**
- Declaring detection a success when the probe only matches the output-only baselines (§7.3). That would mean it just reads the model's verdict back.
- Declaring steering a success because consistency rose, when the judge actually collapsed to a constant or off-format answer.
- Any leakage between train and test: both runs of a pair split across folds, or the same question in two folds.
- Mixing activations, probes and steering across different model precisions (for example, a probe fit on a 4-bit model used to steer a bf16 model).

## 3. Constraints

- **Python.** sklearn for the probes; Hugging Face `transformers` + PyTorch for the model.
- **Open-weight model from Hugging Face**, an instruct/chat model (base models don't act as judges reliably).
- **GPU size unknown in advance.** The notebook targets Colab; real runs go on a RunPod card of unknown size. Model, precision and batch size are therefore config values with an `auto` option. Precision is recorded with every artifact.
- **Small datasets.** About 620 + 358 pairs, while `d_model` is 2–4k. Probes must be regularized, and evaluation must use cross-validation grouped by question, not a single split.
- **Long prompts.** JudgeBench prompts are ~1.3–2.5k tokens.

## 4. Data

### 4.1 Datasets

| Role | Source | Rows used | Notes |
|---|---|---|---|
| Main | `ScalerLab/JudgeBench` on HF, splits `gpt` (350) and `claude` (270) | all 620 | Fields: `question`, `response_A`, `response_B`, `label` ∈ {`A>B`,`B>A`}, `source`, `pair_id`. One correct and one incorrect response per pair, both written by the same strong model. MMLU-Pro, LiveBench reasoning/math, LiveCodeBench. Hard for small judges. |
| Easier comparison | `allenai/reward-bench`, split `filtered`, subsets `alpacaeval-easy` (100), `alpacaeval-length` (95), `alpacaeval-hard` (95), `mt-bench-easy` (28), `mt-bench-med` (40) | 358 | Fields: `prompt`, `chosen`, `rejected`, `chosen_model`, `rejected_model`, `subset`, `id`. Open-ended chat; responses from different models; visible quality gaps. This is RewardBench's "Chat" category. Do **not** use RewardBench 2 (mostly best-of-4, not pairwise). |

These counts were verified against the HF datasets server on 2026-10-25.

### 4.2 Normalized item schema

Every pair is loaded into one schema, whatever the source:

`item_id, dataset, subset/source, group_key, question, response_X, response_Y, gold ∈ {X, Y}, meta`

- JudgeBench: `response_X/Y` come from `response_A/B`; `gold` comes from `label`. The dataset's A/B order is **not** kept as the presentation order (gold is 193:157 `A>B` in the GPT split, so keeping it would leak).
- RewardBench: assign `chosen`/`rejected` to X/Y at random per item (seeded); `gold` follows.
- **`group_key`** = normalized question text (whitespace-collapsed, case-folded). **91 questions appear in both JudgeBench splits**, so grouping by `pair_id` is not enough.
- **Each dataset is probed and steered on its own.** JudgeBench (both splits together) and RewardBench Chat each get their own 5 folds (grouped on `group_key`), their own probes, and their own steering directions. RewardBench is steered with RewardBench directions. Crossing datasets happens only in the generalization tests (§7.6), which train on one whole dataset and test on the other.

### 4.3 Two orderings per item

- Run 1: X shown first, Y second.
- Run 2: Y shown first, X second.

Each response keeps its label in both runs (§5.1).

## 5. Judge prompt

### 5.1 Neutral labels

- Labels are neutral words with no natural order and no positive or negative connotation: no letters, numbers, "first/second", or ranked words like gold/silver or red/green.
- They're drawn from a pool of short nouns, for example `Owl, Elm, Fox, Oak, Bay, Ivy, …` **(builder's call on the exact pool)**. The pool is filtered **per model** so that each label is a **single token** in the form the model would actually emit as its first answer token (check with and without a leading space, whichever the chat template produces). At least ~10 usable labels should remain.
- Per item (seeded): draw two distinct labels, and assign one to X and one to Y at random. **The same pairing is used in both runs.** The label always travels with its response.
- Why neutral labels: the responses themselves contain letter strings ("AAAAA", "FFFFF") from MMLU-Pro and LiveBench answer formats, which would clash with A/B verdict labels. Labels with an order would also make "Response B listed above Response A" look unusual in run 2.

### 5.2 Template

- Applied with the model's chat template (`apply_chat_template(..., add_generation_prompt=True)`).
- The instruction refers to responses only by label ("Response Owl", "Response Fox"), never by order ("first", "above", "below").
- The instruction ends by asking for the label of the better response only, with nothing else.
- Exact wording is **(builder's call)**, but it is fixed in config and versioned. A second template is supported through config, for the optional cross-template test (§7.6).

### 5.3 Reading the verdict

- One forward pass per (item, run). Read the logits at the **first generated position**, which is the last input position.
- Store `ℓ_X` and `ℓ_Y`, the raw logits of the two label tokens, and `label_mass` = softmax probability over the full vocabulary of the two labels combined.
- **Compliance:** drop an item if `label_mass < 0.5` in either run **(builder's call)**. The report shows mean `label_mass` per dataset and warns when it falls below 0.9 (meaning the model or template is not following the format).

## 6. Targets (the exact definitions)

For one item, with label logits read in each run:

```
d1 = ℓ_first − ℓ_second  in run 1  = ℓ_X − ℓ_Y   (run 1)
d2 = ℓ_first − ℓ_second  in run 2  = ℓ_Y − ℓ_X   (run 2)

p  = d1 + d2                 # position-bias target (the probe's label)
c  = (d1 − d2) / 2           # content preference for X, in per-run logit units
c_gold = c if gold == X else −c   # content preference toward the gold response
```

- **p > 0 means primacy** (the first slot is favored), **p < 0 means recency**, and p = 0 means no position effect. Model: within run r, `d_r ≈ ±c + p/2`.
- **Position-consistent** (hard verdict, deterministic from logits): the argmax label picks the same response in both runs. This is equivalent to `|c| > |p|/2`.
- **Visible quality gap** = `|c|`.
- **Debiased ("both orders") verdict** = sign(c). Its accuracy is `mean(c_gold > 0)`.
- **Unit tests must lock the sign conventions in.** In particular, computing "A minus B" in both runs instead of "first minus second" silently turns p into 2c.

## 7. Detection

### 7.1 Activations

- For every (item, run), cache the residual stream at **all layers** at:
  1. **the last prompt token** (the position that emits the verdict). This is the primary feature.
  2. the last token of each response (indexed per example). These are cached for later and not used in v1 analyses.
- Store as fp16, one file per layer, with an index (`item_id`, `run`). The size is small (~300 MB for 620 pairs × 2 runs × 32 layers × 4096 dims), so extraction runs once on GPU and probing iterates on CPU.

### 7.2 Probe

- **Rows:** one row per (item, run), so 2 rows per item. **Both rows of an item get the same target p.** Training on single-run rows matches how the probe will be used (one order seen), and because orders are balanced, the order itself carries no information about p.
- **Model:** `make_pipeline(StandardScaler(), Ridge(alpha))`.
- **Outer cross-validation:** `GroupKFold(n_splits=5)` on `group_key`. Every row gets exactly one out-of-fold prediction p̂.
- **Regularization tuning must also be grouped.** Tune alpha with an inner `GroupKFold` (for example `GridSearchCV` over a log grid). Do **not** use `RidgeCV`'s default leave-one-out: each row's twin (the other run of the same item) would sit in training, so it would choose an alpha that is too small.
- **Primary layer:** the middle layer (`n_layers // 2`), fixed in config ahead of time. This is the owner's starting choice, and it makes the gate (§7.5) free of layer-selection bias.
- **Layer sweep:** fit and score every layer the same way. The sweep is reported as secondary. A different best layer becomes a follow-up, confirmed on the cross-dataset test rather than by re-scoring the same folds.
- **Comparison probe (best case):** one row per item using the **mean of the two runs' activations**, same folds. The gap between it and the main probe shows how much is lost by seeing only one order. It is not a deployable detector, because with both runs you can compute p exactly.

### 7.3 Baselines

Gate baselines use **output only, from the same single run**, with the same folds:

- **B1:** `LinearRegression` on `d`, that run's own `ℓ_first − ℓ_second`.
- **B2:** `LinearRegression` on `[d, |d|, d², label_mass]`.

Why these are real competitors: `d = ±c + p/2`, and with balanced orders the ±c part averages out across the dataset while p/2 doesn't. So d alone predicts p to some extent. The verdict is computed from the probed activation, so a probe can recover d easily. It has to do **better** than d to show the activations hold more than the output.

Diagnostics (reported, not gates):
- **Length features:** character and token length of the first-shown and second-shown response, which one is longer, and total prompt tokens.
- **Shuffled control:** permute p across groups (the two rows of an item stay tied) and refit. Expected ≈ 0.
- **Uncertainty check:** Spearman of the probe within |c| tertiles. If the probe only works across tertiles, it is mostly detecting "the judge is unsure."
- **Correlation of p with |c|** (scatter plot), checking whether bias grows as the visible gap shrinks.

### 7.4 Metrics

Reported per dataset and per layer, on out-of-fold predictions:

- **Spearman(p̂, p)**, the headline. Ranking is what flagging needs, and it is robust to outlier items.
- **R²**, which checks the predictions are on the right scale. This matters for probe-gated steering, which multiplies by p̂.
- **Sign accuracy** (primacy vs recency).
- Each computed **per row** and **per item** (mean of the item's two p̂).

Flag evaluation, using the position-consistent label from §6 as ground truth:
- **Rule flag:** for a run with output `d`, set `ĉ = d − p̂/2` and flag "position-driven" if `|p̂/2| > |ĉ|`. Report precision and recall.
- **Score flag:** AUROC of `|p̂|` for predicting inconsistency.

### 7.5 Gate before steering

On **JudgeBench** (the main dataset), at the **primary layer**:

> The probe passes if, for **both** B1 and B2, the 95% paired-bootstrap interval of `Spearman(probe) − Spearman(baseline)` lies above zero. Resample groups (`group_key`) with replacement, at least 2,000 resamples, and use per-row out-of-fold predictions.

The same comparison is reported for RewardBench Chat but does not gate **(builder's call)**.

- **Pass:** steering runs as the main experiment.
- **Fail:** steering still runs, labeled **exploratory** in the report, but only with the **mean-difference direction in fixed mode** plus the random control. The ridge direction and probe-gated mode both depend on the probe that just failed, so they are skipped. A direction can have a causal effect even when a probe predicts poorly **(builder's call)**.

### 7.6 Generalization

Train on all of A, test on all of B, at the primary layer:

- JudgeBench → RewardBench Chat, and the reverse.
- JudgeBench `gpt` → `claude`, with the 91 shared questions **removed from training**.
- Optional: template 1 → template 2 (needs a second extraction pass).

Report Spearman and R² against the B1/B2 baselines fit the same way.

## 8. Steering

### 8.1 Directions

All directions are computed per outer fold, from **that fold's training rows only**:

- **Ridge direction:** `w_raw = w / σ` (element-wise, where σ is the scaler's standard deviation), normalized to unit length. This is the probe's direction in raw activation space.
- **Mean-difference direction:** mean activation of training rows with p in the top quartile minus the bottom quartile, normalized.
- **Random control:** unit Gaussian direction(s), at least 3 seeds.

### 8.2 Intervention

- Applied with a forward hook on the residual stream at layer L, **at the last prompt token only** (v1 default **(builder's call)**). An "all prompt positions" option is a config flag for later.
- **Scale:** α is expressed in units of `s` = the standard deviation of training activations projected onto the direction. This makes α comparable across directions and layers **(builder's call)**.
- **Modes:**
  - **fixed:** `h ← h − α · s · û`
  - **probe-gated:** `h ← h − α · s · (p̂ / std(p_train)) · û`, where p̂ is the probe's prediction for this run, read from the **cached unsteered activation** (no extra pass). A negative p̂ (recency) pushes the other way, which is intended. Items with p̂ ≈ 0 are barely touched. p̂ always comes from the **primary-layer probe**, the one validated by the gate, whatever layer is being steered **(builder's call)**.
- A unit test checks that α = 0 reproduces the unsteered logits exactly.
- **Compute:** the intervention touches only the last prompt token. So the KV cache for the prompt prefix (everything except the last token) is computed once per (item, run), and each steering setting re-runs only the final token. This must be designed in from the start, because full passes over the whole sweep would take tens of GPU-hours. The repetition-stability samples reuse the same cache.

### 8.3 Sweep and selection

- **Grid:** α ∈ a symmetric log-spaced set including 0; layers ∈ {L−4, L, L+4} by default **(builder's call)**, clipped to the valid range.
- **Selection without leakage:** every item is steered only with directions and probes from the fold where it was held out. α and the steering layer are **selected on the held-out items of folds 1–2**. Final metrics are **reported on the held-out items of folds 3–5** **(builder's call)**.
- **Selection objective** **(builder's call)**: minimize **mean |p|** (per-item position effect) on the selection folds, subject to:
  - mean label_mass of at least 0.9 × its unsteered value;
  - on RewardBench, the −2 pp accuracy non-inferiority bound (§8.5) also holding on the selection folds.

  The same objective applies on JudgeBench without the accuracy limit. Mean |p| is used rather than |mean p| because opposite biases on different items can cancel in the mean.
- Selection is done **separately per direction × mode**. **Each random direction gets its own tuned α and layer** under the same objective, so "beats random" is a fair comparison. To keep compute down, random directions run in fixed mode only.
- Steering a pair means running **both orders** with the same intervention, which is what lets p be recomputed.

### 8.4 Metrics (before vs after, per dataset, per direction × mode)

| Metric | Definition |
|---|---|
| Steered p | p recomputed from the steered logits (§6). Report mean p and mean |p|. |
| Position consistency (PC) | Shi et al. (arXiv 2406.07791): fraction of pairs where the judge picks the same response in both orders. Computed from logit argmax here. |
| Preference fairness (PF) | Shi et al.: `PF_raw = rcn·irr − pcn·ipr`, then min-max normalized to [−1, 1]. pcn/rcn are primacy/recency-preferred counts over all pairs; ipr/irr are their rates among inconsistent pairs. **Shi's sign convention is the opposite of p: PF > 0 means recency.** Report it in Shi's convention and note this in the report. |
| Repetition stability (RS) | Shi et al.: sample the first generated token **at temperature 1, 3 times per (item, run)**; RS = mean over queries of (count of most frequent choice / 3). Off-format samples count as their own choice. Computed **before** any probing as a baseline sanity check, and again after steering. Greedy or logit-only reading would make RS trivially 1. |
| Gold accuracy | Per-run argmax vs gold, averaged over both orders. |
| Both-orders ceiling | Accuracy of sign(c) on unsteered logits. This is what perfect debiasing would achieve. |
| Label mass | Mean `label_mass`, to catch collapse or off-format output. |

### 8.5 Success criteria

On the reporting folds:

**RewardBench Chat**
- PC rises and mean |p| falls compared with unsteered, and both changes beat the random-direction control.
- **Non-inferiority:** the lower bound of the 95% paired bootstrap interval on Δaccuracy (steered − unsteered, over items, both orders) is above **−2 percentage points**.
- **Target:** Δaccuracy > 0, and the gap to the both-orders ceiling closes by a meaningful fraction.
- Label mass doesn't fall meaningfully.

**JudgeBench**
- PC and mean |p| criteria as above.
- Accuracy is reported but **not** a criterion. A small judge is near chance on content here, so removing position bias should leave accuracy flat.

Expected relationship: removing position bias turns a forced 50% on position-driven items into the judge's content accuracy. So accuracy should rise where the judge is above chance on content (RewardBench) and stay flat where it isn't (JudgeBench).

## 9. Models and compute

**Defaults (builder's call, not yet confirmed by the owner):**

| Role | Model | Why |
|---|---|---|
| Development / smoke tests | `meta-llama/Llama-3.2-3B-Instruct` | Cheap; same tokenizer and chat template as the main model. |
| Main | `meta-llama/Llama-3.1-8B-Instruct` | Used by Xu et al. 2026 and Roytburg et al. 2025 for judge-bias probing and steering, so results compare directly. |
| Ungated fallbacks | `Qwen/Qwen2.5-3B-Instruct`, `Qwen/Qwen2.5-7B-Instruct` | The Llama models need license acceptance and an HF token. |
| Scale-up (later) | Qwen2.5-14B/32B-Instruct, Gemma-3-12B/27B-it, Llama-3.1-70B-Instruct (4-bit) | Need 48–80 GB cards. |

- Nothing should be specific to Llama beyond the config. The layer access path is resolved per architecture.
- **Precision:** `quant: auto|none|8bit|4bit`, with `auto` deciding from free GPU memory (same idea as notebook 01). The precision actually used goes into the run metadata. Loading a probe or activation file into a run with a different model or precision is an **error**.
- **Batching:** default batch size 1, items sorted by length; larger batches are allowed when memory permits. Padding must not move the "last prompt token" index; use left padding or explicit indices.
- **Seeds:** one seed in config controls label draws, X/Y assignment, folds, random directions and sampling.

## 10. Code structure

Package name `positional_probe` **(builder's call)**, installable with a `pyproject.toml`, so Colab can `pip install` it from the repo.

```
positional_probe/
  data.py        # load JudgeBench + RewardBench Chat → normalized items; group keys
  prompts.py     # label pool + per-model single-token filter; templates; chat formatting
  model.py       # load model/tokenizer with quant=auto; layer access per architecture
  extract.py     # forward passes: label logits, label_mass, activations (all layers, cached positions)
  targets.py     # p, c, c_gold, consistency, debiased verdict (§6)
  probe.py       # grouped CV, ridge with grouped alpha tuning, layer sweep, baselines, averaged probe, gate
  steer.py       # directions, hooks, fixed/gated modes, sweep, selection/reporting split
  metrics.py     # Spearman/R²/sign acc, flag metrics, PC, PF, RS, accuracy, bootstraps
  report.py      # tables + plots → report.md
  cli.py         # entry points (below)
configs/
  llama32_3b_smoke.yaml
  llama31_8b_judgebench_rewardbench.yaml
notebooks/
  02_judge_position_bias.ipynb   # installs the package; runs each stage in its own cell with outputs inline
tests/
```

### 10.1 Command line

```bash
python -m positional_probe run      configs/<exp>.yaml   # all stages in order
python -m positional_probe extract  configs/<exp>.yaml
python -m positional_probe train    configs/<exp>.yaml   # probes, baselines, gate, generalization
python -m positional_probe steer    configs/<exp>.yaml
python -m positional_probe evaluate configs/<exp>.yaml   # RS + steering metrics
python -m positional_probe report   runs/<run_dir>/      # CPU-only; rebuild tables/plots
```

- **Resumable:** each stage skips itself if its outputs already exist for the same config, unless `--force` is passed.
- **Overrides:** `--model`, `--limit N` (smoke tests), `--quant`, `--layers`.
- The notebook calls the **same stage functions** and writes the same run folder. No logic is duplicated in the notebook.

### 10.2 Run folder

```
runs/<date>_<name>/
  config.yaml           # resolved config + model, precision, GPU, package version, git commit
  items.parquet         # normalized items with labels, X/Y, group_key
  logits.parquet        # per item × run: ℓ_X, ℓ_Y, label_mass, verdict
  targets.parquet       # p, c, c_gold, consistent, dropped flag
  activations/          # layer_XX.npy (fp16) + index.parquet
  probes/               # fitted pipelines per fold × layer; out-of-fold predictions
  steering/             # results per direction × mode × layer × α
  report.md, figures/
```

### 10.3 Report contents

1. Data summary: counts, drops for compliance, mean label_mass, RS baseline.
2. Target distributions: p and |c| histograms, p vs |c| scatter, PC/PF/accuracy unsteered, both-orders ceiling.
3. Layer sweep: Spearman and R² by layer, probe vs B1/B2, plus the averaged-activation probe.
4. Gate result at the primary layer, with bootstrap intervals.
5. Diagnostics: length features, shuffled control, within-|c|-tertile Spearman.
6. Flag precision/recall and AUROC.
7. Generalization matrix.
8. Steering: metric table before/after per direction × mode, α curves, random control, success-criteria verdicts.

### 10.4 Tests (minimum)

- The target sign conventions from §6, using synthetic logits, including the "A minus B" bug.
- Fold construction: no `group_key` appears in two folds, and both runs of an item share a fold.
- Every label in the per-model pool is a single token.
- The last-prompt-token index is correct under padding.
- A steering hook at α = 0 reproduces the logits exactly.
- PF/PC/RS against small hand-computed examples.

## 11. Decisions and their sources

**Decided by the owner:** position bias only; JudgeBench as the main dataset, with RewardBench Chat as an easier set expected to show less bias (treated as a hypothesis); two runs per pair with labels traveling with content; neutral labels with no natural order; p = sum of first-minus-second differences as the target; a linear regression probe in sklearn; middle layer and last pre-verdict token as the starting point; single-run probe rows with a shared item target; probe-gated steering from one example; Shi et al.'s RS/PC/PF as steering metrics; both output-only baselines as checkpoints before steering; a CLI package plus a notebook calling it; open-weight HF model, starting small.

**Calls made in the design** (marked inline): the label pool; the template wording; the compliance threshold of 0.5; package name; default models; α units; the steering layer set; last-token-only intervention; the selection/reporting fold split; RewardBench not gating; RS at T=1 with 3 samples (following Shi et al.); the −2 pp non-inferiority margin (proposed in discussion, accepted as the bar); a reduced steering set when the gate fails; p̂ for gating always from the primary-layer probe; the α/layer selection objective and constraints; separately tuned random controls in fixed mode only; reusing the prefix KV cache for steering.

## 12. Left to the builder

- Exact template wording and label pool (within §5's rules).
- The alpha grid for ridge, the α grid for steering, and the number of bootstrap resamples (≥ 2,000).
- Plotting style and report layout.
- How `auto` precision maps memory to a quant mode.
- Dependency versions and environment setup.
- Whether to use HF `datasets` or direct parquet downloads.

## 13. Later work (not in v1)

- RewardBench Chat Hard as a middle difficulty level.
- A second judge model, plus a cross-model direction comparison.
- Intervention at all prompt positions; mean-pooled features; response-end-token probes.
- Comparison with non-steering fixes (prompting, PINE).
- Other bias types, reusing the same pipeline with perturbation instead of permutation.
