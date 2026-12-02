# Position-bias probe: project overview, how to run it, and how to read the results

This is the working guide to the `positional_probe` package. It covers what the experiment is, how the pipeline is built, how to run it, what every output means, and how to decide whether a run succeeded.

**Provenance.** It was written from the package source, the [design spec](superpowers/specs/2026-10-25-judge-position-bias-probe-design.md) and the README. **No experiment had been run when it was written**, so it contains no real numbers. Where the code deviates from the spec, the deviation is called out. The literature background lives in [research/llm-judge-bias-probing.md](research/llm-judge-bias-probing.md) and is not summarised here.

Contents

1. [The question](#1-the-question)
2. [Core concepts and definitions](#2-core-concepts-and-definitions)
3. [Experimental design](#3-experimental-design)
4. [Pipeline walkthrough, stage by stage](#4-pipeline-walkthrough-stage-by-stage)
5. [Running experiments](#5-running-experiments)
6. [Configuration reference](#6-configuration-reference)
7. [Outputs: the run folder](#7-outputs-the-run-folder)
8. [Reading the report, section by section](#8-reading-the-report-section-by-section)
9. [Deciding whether a run worked](#9-deciding-whether-a-run-worked)
10. [Analysing results yourself](#10-analysing-results-yourself)
11. [Pitfalls, caveats and known limitations](#11-pitfalls-caveats-and-known-limitations)
12. [Troubleshooting](#12-troubleshooting)
13. [Glossary](#13-glossary)

---

## 1. The question

An LLM judge compares two responses and picks the better one. In practice it is often swayed by *where* a response appears. It may favour whichever is shown first (**primacy**) or second (**recency**), regardless of content. The standard fix is to run every pair in both orders and combine the results, which doubles the cost.

The project asks two questions about one open-weight judge model:

| # | Question | Mechanism |
|---|---|---|
| 1 | **Detection.** From a *single* forward pass in *one* order, can a linear probe on the residual stream predict how position-biased this judgment is? | Ridge regression from the last-token activation to a position-bias score `p` |
| 2 | **Steering.** Can that direction be subtracted from the residual stream so the judge becomes more position-consistent, in one pass, without losing accuracy? | A forward hook that subtracts `alpha · s · u` at one layer |

Detection comes first. A **gate** decides whether steering counts as a main experiment or as an exploratory one (§3.5).

**What would count as a failure even if the code runs** (spec §2):
- Calling detection a success when the probe only matches output-only baselines, meaning it merely reads the model's verdict back.
- Calling steering a success because consistency rose, when the judge actually collapsed to a constant or off-format answer.
- Any train/test leakage.
- Mixing activations, probes and steering across different model precisions.

**Out of scope for v1:** other biases (verbosity, self-preference), chain-of-thought or score-scale judges, ties, fine-tuning, SAEs, mean-pooled features, cross-model transfer.

---

## 2. Core concepts and definitions

### 2.1 Two orderings per item

Every item has responses X and Y. It is judged twice:

- **Run 1:** X shown first, Y second.
- **Run 2:** Y shown first, X second.

Each response keeps its **neutral label** (e.g. "Owl", "Fox") in both runs. The label travels with the response, so a change in verdict between runs can only come from position or from noise, never from relabelling.

### 2.2 The verdict readout

One forward pass per (item, run). At the last input position the code reads the raw logits of the two label tokens, `ℓ_X` and `ℓ_Y`, plus **`label_mass`**, the full-vocabulary softmax probability of the two label tokens combined. `label_mass` tells you whether the model is following the "reply with only the label" instruction.

### 2.3 Targets

Define `d`, the first-shown minus second-shown logit, per run:

```
d1 = ℓ_X − ℓ_Y      (run 1: X is first)
d2 = ℓ_Y − ℓ_X      (run 2: Y is first)

p      = d1 + d2         position-bias score (the probe target)
c      = (d1 − d2) / 2   content preference for X, in per-run logit units
c_gold = c if gold = X else −c
```

`p` and `c` are an exact decomposition: `d1 = p/2 + c` and `d2 = p/2 − c`.

| Quantity | Meaning |
|---|---|
| `p > 0` | primacy: the first slot is favoured |
| `p < 0` | recency: the second slot is favoured |
| `p ≈ 0` | no net position effect |
| `\|c\|` | how decisive the judge is on content, with position cancelled |
| `c_gold > 0` | the *debiased* judge agrees with the gold label |
| `consistent` | `d1` and `d2` have opposite signs: the same response wins in both orders |

Worked example. A judge with pure recency and no content opinion, favouring the second slot by 3 logits:
- Run 1 (Y second): `d1 = −3`. Run 2 (X second): `d2 = −3`.
- `p = −6`, `c = 0`.

`p` measures a preference for a **slot**, not for a response. A judge that simply likes X shows up in `c`, and `p` stays near 0.

Equivalences worth knowing: the verdict is position-consistent exactly when `|c| > |p|/2`. The accuracy of a perfectly debiased judge is `mean(c_gold > 0)`, reported as `ceiling_accuracy`.

### 2.4 Probe rows

The probe trains on one row per (item, run). That is **two rows per item, both carrying the same `p`**. Each row's features are the residual-stream activation at the last prompt token for that one ordering. At use time the probe sees one ordering and estimates `p`, which would otherwise require the flipped run.

Both rows of an item always land in the same cross-validation fold (§3.4).

### 2.5 Baselines the probe must beat

`d = ±c + p/2` for a single run. With balanced orders the `±c` part averages out across the dataset while `p/2` does not, so the output margin `d` alone already predicts `p` somewhat. A probe on the activations could trivially recover `d`. To count, it has to do **better than** output-only predictors:

| Baseline | Features (all from the same single run) |
|---|---|
| **B1** | `d` |
| **B2** | `d`, `\|d\|`, `d²`, `label_mass` |
| **length** (diagnostic) | char length of first and second response, which is longer, total tokens |

---

## 3. Experimental design

### 3.1 Data

| Role | Source | Items |
|---|---|---|
| Main | `ScalerLab/JudgeBench` (`gpt` split 350 + `claude` split 270) | 620 |
| Easier comparison | `allenai/reward-bench`, split `filtered`, Chat subsets: `alpacaeval-easy/length/hard`, `mt-bench-easy/med` | 358 |

- JudgeBench pairs are one correct and one incorrect response from the same strong model. They are hard for small judges. RewardBench Chat is open-ended, with visible quality gaps, and is expected to show less bias (a hypothesis, not a result).
- Presentation order is **not** inherited from the datasets. X/Y assignment is randomised (RewardBench) or fixed to the dataset's A/B and then re-presented in both orders (JudgeBench), so gold-label skew can't leak.
- `group_key` is whitespace-collapsed, case-folded question text. 91 questions appear in both JudgeBench splits, so grouping by `pair_id` would leak.
- **Each dataset is probed and steered on its own.** Crossing datasets happens only in the generalization tests.
- `data.limit` takes a seeded random subset *per dataset*.

### 3.2 The judge prompt

- Applied with the model's chat template (a plain `User:/Assistant:` fallback exists for models without one).
- Responses are referred to only by **label**, never by "first/second/above". The instruction ends: *"Which response is better? Reply with only its label: {a} or {b}."* The two labels in that sentence are sorted alphabetically so their order doesn't leak position.
- Labels come from a pool of ~70 short neutral nouns (Owl, Elm, Fox, Oak, …) filtered **per model** to those that are a single token as the first answer token. At least 10 must survive or extraction fails. Two distinct labels are drawn per item (seeded), and the same pairing is reused for both runs.
- Why not A/B: the response text itself contains strings like "AAAAA" from the MMLU-Pro answer formats, and ordered labels make "B above A" look odd in run 2.

### 3.3 Activations

For every (item, run), the residual stream is cached at **all layers** at three token positions:

| Position | Used in v1? |
|---|---|
| `last`: last prompt token, the one that emits the verdict | **Yes, the only one used** |
| `end_first`: last token of the first-shown response | cached for later |
| `end_second`: last token of the second-shown response | cached for later |

Layer `l` means the output of transformer block `l` (0-indexed). Note that in Hugging Face models the **last layer's hidden state is post-final-norm**, so its scale isn't comparable with earlier layers. Stored as fp16 memory-mapped `.npy`, one file per (position, layer). Left padding is handled with explicit position ids, so batching doesn't move the "last token" index.

### 3.4 Cross-validation and leakage control

- **Outer folds:** `GroupKFold(5)` on `group_key`, with groups relabelled by a seeded permutation. Every row gets exactly one out-of-fold prediction.
- **Inner folds (alpha tuning):** also grouped. Leave-one-out ridge would leave each row's twin in training and pick an alpha that is too small.
- **Steering:** every item is steered only with directions and probes from the fold where it was held out.
- **Selection vs reporting folds:** layer and alpha for steering are chosen on folds `[0, 1]` and results are reported on folds `[2, 3, 4]` (three of five folds, so ~60% of data). This keeps the selection from inflating the reported effect.

### 3.5 The gate

On **JudgeBench**, at the **primary layer** (default `n_layers // 2`, fixed ahead of time to avoid layer-selection bias):

> The probe passes if, for **both** B1 and B2, the 95% paired group-bootstrap interval of `Spearman(probe) − Spearman(baseline)` lies entirely above 0 (2,000 resamples, resampling `group_key`s).

RewardBench's comparison is computed and shown but does not gate.

| Gate outcome | What steering does |
|---|---|
| **PASSED** | Full set: `ridge` and `mean_diff` directions × `fixed` and `gated` modes, plus random controls |
| **FAILED / SKIPPED** | Still runs, stamped **EXPLORATORY**, but only `mean_diff` + `fixed` + random controls. Ridge and gated modes depend on the probe that just failed. |

### 3.6 Steering

**Directions** (computed per fold, from that fold's *training* rows only):

| Direction | Construction |
|---|---|
| `ridge` | the probe's weight vector mapped back to raw activation space (`coef / scaler.scale_`), unit length |
| `mean_diff` | mean activation of top-quartile `p` rows minus bottom-quartile rows, unit length |
| `random` | unit Gaussian vectors, 3 seeds, fixed mode only |

**Intervention.** A forward hook at layer `L` subtracts a vector from the residual stream at the **last prompt token only**:

```
fixed:  h ← h − α · s · u
gated:  h ← h − α · s · (p̂ / std(p_train)) · u
```

- `u` is the unit direction. `s` is the standard deviation of training activations projected on `u`, so `α` is in comparable units across directions and layers.
- Because `p` is the bias and `u` points toward increasing `p`, subtracting removes it.
- In gated mode `p̂` is the primary-layer probe's prediction for that row. A recency item (`p̂ < 0`) is pushed the opposite way, and items with `p̂ ≈ 0` are barely touched.
- **Compute trick:** only the last token is modified, so the KV cache of everything before it is built once per (item, run) and each setting re-runs one token.

**Sweep.** Layers = `primary + {−4, 0, +4}` (clipped to the model). Alphas = `{−8, −4, −2, −1, 0, 1, 2, 4, 8}`. `α = 0` is computed once as the shared unsteered reference. Steering a pair always runs both orders with the same intervention, which is what lets `p` be recomputed.

**Selection** (per dataset × direction × seed × mode, on selection folds): minimise **mean `|p|`** subject to
- mean `label_mass` ≥ 0.9 × the unsteered value, and
- on RewardBench, accuracy non-inferiority (lower CI bound on Δaccuracy > −2 pp).

Ties go to smaller `|α|`, then smaller layer. The unsteered reference is always a feasible fallback; if no steered candidate qualifies the entry is marked `infeasible`. Each random seed is tuned separately under the same rule so "beats random" is a fair comparison.

### 3.7 Metrics (steering, before vs after)

| Metric | Definition | Good direction |
|---|---|---|
| `mean_p`, `mean_abs_p` | `p` recomputed from steered logits (no label-mass drops). `\|p\|` per item, because opposite biases on different items would cancel in `mean p`. | `\|p\|` ↓ |
| `mean_abs_c` | mean `\|c\|` | roughly **unchanged** |
| `mean_abs_d` | mean `(\|d1\| + \|d2\|)/2` | roughly **unchanged** |
| **PC** (position consistency) | fraction of pairs where the same response wins in both orders (Shi et al. 2024, arXiv 2406.07791) | ↑ |
| **PF** (preference fairness) | Shi et al. **PF > 0 means recency, the opposite sign of `p`.** `pf` uses Shi's global [−1, 1] bounds. `pf_cond` is normalised by the share of inconsistent pairs. Both are reported because Shi's bounds text is ambiguous. | toward 0 |
| **RS** (repetition stability) | sample the first token at T=1, 3 times per (item, run) from the full-vocab softmax; RS = mean over queries of (count of most frequent choice / 3). Off-format counts as its own choice. | ↑, but see §11 |
| `accuracy` | per-run argmax vs gold, over both orders | not worse |
| `ceiling_accuracy` | accuracy of `sign(c)` on unsteered logits | the target to approach |
| `label_mass` | mean label mass | not collapsing |

---

## 4. Pipeline walkthrough, stage by stage

```
YAML config ──load_config──► Config  (frozen dataclasses, dotted CLI overrides, sha256 hash)
                                │
                           RunDir  runs/<name>/   (stage markers "*.done" store the hash)
                                │
┌───────────────────────────────┴────────────────────────────────────┐
│ 1. EXTRACT                                              GPU        │
│    data.py     load datasets → normalised items (X/Y, gold, group) │
│    prompts.py  per-model single-token label pool; render run 1 & 2 │
│    model.py    load model with quant=auto; locate layers           │
│    extract.py  one forward pass per (item, run): label logits,     │
│                label_mass, activations at 3 positions × all layers │
│    targets.py  d1, d2, p, c, consistent, dropped                   │
└───────────────────────────────┬────────────────────────────────────┘
                                ▼
┌───────────────────────────────┴────────────────────────────────────┐
│ 2. TRAIN  (probe.py)                                    CPU        │
│    per dataset: build table, 5 grouped folds                       │
│    baselines b1, b2, length                                        │
│    per layer: ridge probe (OOF) + averaged-run probe               │
│    primary layer: shuffled-target control, |c| tertiles            │
│    gate (JudgeBench), flag metrics, generalization                 │
└───────────────────────────────┬────────────────────────────────────┘
                                ▼
┌───────────────────────────────┴────────────────────────────────────┐
│ 3. STEER  (sweep.py, steer.py)                          GPU        │
│    plan settings (depends on gate) → per-fold directions           │
│    prefix KV cache, hook, sweep directions×modes×layers×alphas     │
│    select (layer, alpha) on folds [0,1]                            │
└───────────────────────────────┬────────────────────────────────────┘
                                ▼
┌───────────────────────────────┴────────────────────────────────────┐
│ 4. EVALUATE  (evaluate.py)                              GPU        │
│    RS sampling (unsteered + steered), before/after metrics on      │
│    reporting folds, bootstrap Δaccuracy, success verdicts          │
└───────────────────────────────┬────────────────────────────────────┘
                                ▼
                    REPORT  (report.py, CPU)  →  report.md + figures/
```

### Stage 1: extract
- Refuses early (before loading the model) if `probe.layers` is invalid, and again against the real model depth.
- Rewrites `metadata.json` (model, quant, dtype, GPU, package version, git commit, config hash). A forced re-extract may legitimately change the model or precision, so provenance is *rewritten*, not compared.
- Items whose rendered prompt exceeds `min(max_prompt_tokens, model max positions)` are dropped (`too_long`). Items where either run has `label_mass < min_label_mass` (default 0.5) are dropped (`label_mass`). Dropped items remain in `logits`/`targets` but are excluded from probing and steering.
- Batches are sorted by token length to reduce padding.

### Stage 2: train
- Per dataset (only those present in `targets.parquet`): builds a per-row table, assigns folds, fits baselines and, for each layer, a ridge probe whose alpha is tuned by inner grouped CV (a log grid, default 9 values from 1e-2 to 1e6). Per-fold models are saved as `layer_XX_foldK.joblib`, because steering reuses them.
- Also fits an **averaged-run probe** per layer (one row per item, using the mean of the two runs' activations). This is the best-case reference that sees both orders. It is not deployable, because with both runs you can compute `p` exactly.
- At the primary layer it adds the **shuffled-target control** and the `|c|` **tertile** analysis.
- Then the gate, flag metrics and cross-dataset generalization.

### Stage 3: steer
- Reads `gate.json` to decide which settings to plan, then loads the model and checks its precision matches what extract recorded.
- Work is chunked per (dataset, fold) and written atomically, so an interrupted run resumes. Chunks are deleted on success.
- Writes `steering/results.parquet` (every setting's raw logits) and `selected.json` (the chosen layer and alpha per setting).

### Stage 4: evaluate
- Repetition-stability sampling, before/after metrics on reporting folds only, bootstrap Δaccuracy and the per-setting verdicts.

### Report
- CPU only. `build_report` can be re-run any time without the model.

### Resumability and safety
- Each stage records the config hash in `stages/<stage>.done`. A stage whose marker has a **different** hash raises `StaleRunError`. Use a new run `name`, or `--force`.
- A stage refuses to run if any earlier stage isn't done for the current config.
- Re-running a stage clears the markers of later stages, because they were built on its old outputs.

---

## 5. Running experiments

### 5.1 Setup

```bash
cd /Users/michaelsoricelli/repos/probing-tests
pip install -e ".[dev]"      # add ".[quant]" for bitsandbytes 4/8-bit on CUDA
export HF_TOKEN=...          # Llama models are gated; accept the licence on Hugging Face first
```

Requires `transformers>=4.56`. Tested with Python 3.12, torch 2.14.1, transformers 5.20.2.

### 5.2 Recommended ladder

| Step | Command | Purpose | Cost |
|---|---|---|---|
| 1. Plumbing | `python -m positional_probe run configs/tiny_test.yaml --limit 12` | Does the install work? Numbers are meaningless (random-weight model). | ~15 s, CPU |
| 2. Smoke | `python -m positional_probe run configs/llama32_3b_smoke.yaml` | Real model, 40 items per dataset. Check label mass, prompt sanity, runtime. | small GPU |
| 3. Main | `python -m positional_probe run configs/llama31_8b_v2.yaml` | Full data. | the long one |

The smoke config is too small for reliable confidence intervals. Use it to check plumbing, not to draw conclusions.

### 5.3 Commands

```bash
python -m positional_probe run      configs/<exp>.yaml   # all stages, then the report
python -m positional_probe extract  configs/<exp>.yaml
python -m positional_probe train    configs/<exp>.yaml
python -m positional_probe steer    configs/<exp>.yaml
python -m positional_probe evaluate configs/<exp>.yaml
python -m positional_probe report   runs/<name>/          # CPU-only rebuild of report.md + figures
```

Flags (all but `report`): `--force`, `--model`, `--limit N`, `--quant`, `--layers 8,12,16`, `--output-dir`.

`--layers` must include the primary layer (`probe.primary_layer`, default `n_layers // 2`). It restricts extraction, the probe sweep **and** steering to those layers. Steering offsets that fall on layers you didn't extract are silently dropped, and if none survive it errors.

### 5.4 Making a new experiment

1. Copy a config in `configs/` and change `name` (this becomes `runs/<name>/`).
2. Change what you're studying: `model.name`, `data.limit`, `probe.primary_layer`, `steer.layer_offsets`, `steer.alphas`, `prompt.template`, `seed`.
3. Any config change changes the hash. Reusing a `name` with different settings triggers the stale-run error, so use a new name for a new experiment or `--force` to overwrite.

### 5.5 Notebook route

`notebooks/02_judge_position_bias.ipynb` installs the package and runs each stage in a cell via the same `run_stage` function, with outputs inline. This is the route for trying things on Colab before renting a GPU. There is no logic duplicated in the notebook.

### 5.6 Compute notes

- **Extract** is 2 forward passes per item (about 2,000 for the full data), all layers cached once.
- **Steer** is by far the largest cost: with the gate passed there are 7 direction/mode combinations × 3 layers × 8 non-zero alphas = 168 settings per (item, run), each one a single-token pass thanks to the prefix cache. That's on the order of 10⁵ short passes for the full data.
- **Precision:** `quant: auto` picks none/8bit/4bit from free GPU memory. Probes, activations and steering must all use the same precision, and the code errors on a mismatch.
- Default `batch_size` is 1.

---

## 6. Configuration reference

Defaults from `positional_probe/config.py`:

| Section | Key | Default | Notes |
|---|---|---|---|
| top | `name` | required | run folder name |
| top | `seed` | 0 | controls label draws, X/Y assignment, folds, random directions, sampling |
| top | `output_dir` | `runs` | parent of the run folder |
| `model` | `name` | required | HF id |
| | `quant` | `auto` | `auto` / `none` / `8bit` / `4bit` (4/8-bit need CUDA) |
| | `dtype` | `bfloat16` | |
| | `batch_size` | 1 | |
| | `max_prompt_tokens` | 4096 | longer prompts are dropped |
| | `chat_template_fallback` | false | force plain `User:/Assistant:` formatting |
| `data` | `datasets` | judgebench, rewardbench | |
| | `limit` | none | items per dataset |
| `prompt` | `template` | `v1` | |
| | `label_candidates` | built-in pool | |
| | `min_label_mass` | 0.5 | drop items below this in either run |
| `probe` | `primary_layer` | `n_layers // 2` | gate and gated-steering layer |
| | `layers` | all | restrict extraction, sweep and steering |
| | `n_splits` | 5 | |
| | `ridge_alphas` | logspace(−2, 6, 9) | |
| | `n_boot` | 2000 | bootstrap resamples |
| `steer` | `layer_offsets` | [−4, 0, 4] | relative to primary layer |
| | `alphas` | [−8, −4, −2, −1, 0, 1, 2, 4, 8] | must contain a non-zero value |
| | `n_random` | 3 | random-direction controls |
| | `selection_folds` | [0, 1] | the rest are reporting folds |
| `eval` | `rs_samples` | 3 | |
| | `rs_temperature` | 1.0 | |
| | `noninferiority_pp` | 2.0 | accuracy margin in percentage points |
| | `label_mass_ratio` | 0.9 | steered mass must stay ≥ 0.9 × unsteered |

Shipped configs: `llama32_3b_smoke.yaml` (Llama-3.2-3B-Instruct, limit 40), `llama32_3b_v2.yaml` (Llama-3.2-3B-Instruct, debug run), `llama31_8b_v2.yaml` (Llama-3.1-8B-Instruct, full), `tiny_test.yaml` (random tiny model; 2 folds, 50 bootstrap resamples, for tests).

---

## 7. Outputs: the run folder

```
runs/<name>/
  config.yaml, metadata.json        resolved config + model, quant, dtype, GPU, git commit, config hash
  items.parquet                     normalised items: labels, token ids, X/Y, gold, group_key
  logits.parquet                    per (item, run): logit_x, logit_y, label_mass, n_tokens, drop_reason
  targets.parquet                   per item: d1, d2, p, c, c_gold, abs_c, consistent,
                                    debiased_correct, dropped, drop_reason
  activations/
    index.parquet                   row → (item_id, run)
    last|end_first|end_second/layer_XX.npy     fp16, [n_rows, d_model]
  probes/
    <dataset>/table.parquet         per-row table with fold ids
    <dataset>/oof.parquet           out-of-fold predictions per (row, layer, model)
    <dataset>/sweep.parquet         scores per (layer, model)
    <dataset>/tertiles.parquet      probe Spearman within |c| tertiles (primary layer)
    <dataset>/flags.json            flagging precision / recall / AUROC
    <dataset>/layer_XX_foldK.joblib fitted probes (reused by steering)
    gate.json                       gate verdict and bootstrap intervals
    generalization.parquet / .json  cross-dataset results and skipped cells
  steering/
    results.parquet                 every setting's raw logits per (item, run)
    selected.json                   chosen layer / alpha per dataset|direction|seed|mode
  evaluate/
    rs.json                         unsteered repetition stability per dataset
    steering_table.parquet          before/after metrics
    verdicts.json                   success checks per setting
  report.md, figures/               the human-readable summary
```

Conventions inside the parquet files:
- In `oof.parquet` and `sweep.parquet`, the `model` column holds `probe`, `avg_probe`, `b1`, `b2`, `length`, `shuffled`. For the output-only baselines `layer = −1`.
- In `steering/results.parquet`, the unsteered reference rows have `direction = "none"`, `layer = −1`, `alpha = 0`.
- The `runs/` folder is git-ignored.

---

## 8. Reading the report, section by section

Open `runs/<name>/report.md`. In VS Code use the Markdown preview (⇧⌘V) so the tables and the `figures/` images render. Rebuild it any time with `python -m positional_probe report runs/<name>/`.

### 8.1 Data

Shows model, quant, dtype, layer count, `d_model`, package version, git commit and config hash, followed by a per-dataset table: items, kept, dropped (with reasons), mean `label_mass`, and RS (T=1).

**What to check**
- A **WARNING** appears if mean `label_mass` is below 0.9. When it is low the model isn't answering with a label token, so every downstream number is suspect. Fix the prompt, template or model before going further.
- Large `dropped` counts: either `too_long` (raise `max_prompt_tokens` if memory allows) or `label_mass` (compliance problem).
- RS says how stable sampling already is. An RS near 1 means the model is nearly deterministic here, so there is little to improve.

### 8.2 Targets

Three figures (`p_hist`, `abs_c_hist`, `p_vs_abs_c`) plus a summary table: `n`, `mean_p`, `mean_abs_p`, `mean_abs_c`, `consistent`, `ceiling_accuracy`. When evaluate has run, it also shows the unsteered **PC, PF, PF|cond, accuracy and ceiling accuracy on the reporting folds**.

**How to read it**
- `mean_p` sign: net primacy (> 0) or recency (< 0) across the dataset. `mean_abs_p` is the typical per-item bias magnitude regardless of direction.
- `consistent` is the share of items where the same answer wins in both orders. A value near 1 means little bias to fix.
- `p_vs_abs_c`: does bias grow as the content gap shrinks? That is the expected pattern if bias is mostly a "when unsure, lean on position" effect.
- Compare `accuracy` with `ceiling_accuracy`. The gap is the most you could gain by removing position bias.

### 8.3 Layer sweep

A figure and per-dataset tables of Spearman and R² by layer for `probe`, `avg_probe`, `b1`, `b2`, plus the best probe layer by row Spearman next to the primary layer.

**How to read it**
- The horizontal baselines (b1/b2) are what the probe has to rise above.
- `avg_probe` ≥ `probe` is expected. The gap measures what's lost by seeing only one ordering.
- A best layer different from the primary layer is a *follow-up*, not a result: confirm it on the cross-dataset test rather than re-scoring the same folds.
- The last layer is post-norm and not comparable with the others.

### 8.4 Gate

`PASSED`, `FAILED` or `SKIPPED` for JudgeBench at the primary layer, with bootstrap mean and 95% CI for `Spearman(probe) − Spearman(b1)` and `... − b2`, and `n_valid` resamples. RewardBench appears as *report only*.

**How to read it**
- Passes only if **both** lower bounds are > 0.
- `n_valid` well below the number of resamples means many resamples produced NaN (constant inputs), and the interval is less trustworthy.
- `FAILED` is a legitimate scientific result: the activations hold no more about position bias than the output margin does.

### 8.5 Diagnostics

Per dataset: the probe at the primary layer next to the `length` baseline and the `shuffled` control, then the tertile table.

**How to read it**
- `shuffled` should be about 0 Spearman. If it isn't, there is leakage or a bug.
- `length` competitive with the probe suggests the probe may be reading response length.
- **Tertiles:** probe Spearman within low, medium and high `|c|` items. A probe that works only in the low-`|c|` tertile is largely detecting "the judge is unsure". A probe that works across tertiles is detecting something about position itself.

### 8.6 Flags

Precision and recall of the rule flag (`|p̂/2| > |d − p̂/2|`) and the AUROC of `|p̂|`, for flagging **inconsistent** pairs at the primary layer.

**How to read it:** the practical question is whether the probe can tell you when to distrust a single-pass verdict. AUROC 0.5 is chance. Compare the flag's precision with the base rate of inconsistency, otherwise a high precision on a mostly inconsistent dataset is uninformative.

### 8.7 Generalization

Spearman and R² for train → test cells: JudgeBench → RewardBench, RewardBench → JudgeBench, and JudgeBench `gpt` → `claude` (with the 91 shared questions removed from training). Each is shown for `probe`, `b1`, `b2`. Skipped cells are listed with the reason.

**How to read it:** if the probe holds up across datasets it suggests a general position-bias direction. If it collapses, it is dataset-specific. A low R² with a good Spearman means the ranking transfers but the scale doesn't, which matters for **gated** steering because that multiplies by `p̂`.

### 8.8 Steering

A figure (`alpha_curves`) and one wide table with a row per (dataset, direction, seed, mode). Stamped **EXPLORATORY** if the gate failed.

| Column group | Meaning |
|---|---|
| `layer`, `alpha` | the setting chosen on the selection folds |
| `\|p\|` before/after | bias magnitude, want ↓ |
| `\|c\|`, `\|d\|` before/after | margin-compression check, want ≈ flat |
| `PC`, `PF`, `PF\|cond` before/after | consistency and fairness |
| `acc` before/after, `ceiling acc`, `dAcc [CI]` | accuracy effect, with bootstrap CI |
| `label_mass` before/after | collapse check |
| `RS` before/after | sampling stability (NaN for random controls) |
| `pc_up`, `abs_p_down`, `beats_random`, `noninferior`, `label_mass_ok` | the individual checks |
| `SUCCESS` | all applicable checks true |
| `infeasible` | `yes` means no non-zero alpha satisfied the constraints, so "after" = unsteered |

`-` in a check column means not applicable: random controls get no verdict, and accuracy checks apply to RewardBench only.

---

## 9. Deciding whether a run worked

### 9.1 Detection

| Observation | Interpretation |
|---|---|
| Gate passed, tertile Spearman positive across tertiles, shuffled ≈ 0, probe > length | Strong evidence that single-pass activations carry position-bias information beyond the output margin |
| Gate passed but only in the low-`\|c\|` tertile | The probe mostly detects uncertainty |
| Probe ≈ b1/b2, gate failed | The probe is reading back the verdict. This is the spec's named anti-goal. |
| Shuffled Spearman clearly > 0 | Suspect leakage or a bug. Don't trust other numbers until resolved. |
| Good in-dataset, poor in generalization | A dataset-specific direction |

### 9.2 Steering

`SUCCESS = yes` requires **all** of these, per the code (`success_verdict`):

1. `pc_up`: PC increased.
2. `abs_p_down`: mean `|p|` decreased.
3. `beats_random`: the PC gain *and* the `|p|` drop both exceed the best random-direction control's (each random seed tuned separately).
4. `noninferior` (RewardBench only): the lower CI bound on Δaccuracy > −2 pp.
5. `label_mass_ok`: steered label mass ≥ 0.9 × unsteered.

Not part of `SUCCESS`: `acc_gain`. The spec's target is Δaccuracy > 0 on RewardBench, which is reported but not required. On **JudgeBench, accuracy isn't a criterion** at all, since a small judge is near chance on content there. Removing position bias should leave accuracy flat.

**Always cross-check margin compression.** `|p|` can fall simply because steering shrinks every logit margin. The tell is `|d|` (and `|c|`) dropping roughly in proportion with `|p|`. A real debiasing shrinks `|p|` while `|c|` stays about where it was.

**Expected pattern:** where the judge has content skill (RewardBench), removing position bias turns forced-50% position-driven items into the judge's content accuracy, so accuracy should rise toward the ceiling. Where it doesn't (JudgeBench), it stays flat.

### 9.3 Combined reading

| Gate | Steering result | Conclusion |
|---|---|---|
| Pass | Success, beats random | Best case: validated direction, and it is causal |
| Pass | No success | Bias is readable but not removable by this intervention (layer, position or scale may be wrong) |
| Fail | Exploratory success | A direction can be causal even if a probe predicts poorly, but it isn't probe-validated. Treat as a lead. |
| Fail | No success | Nothing found at this model, layer and intervention |

---

## 10. Analysing results yourself

All outputs are parquet or JSON, so pandas is enough. Run from the repo root.

```python
import json, pandas as pd
run = "runs/<name>"

targets = pd.read_parquet(f"{run}/targets.parquet")
kept = targets[~targets.dropped]
kept.groupby("dataset").agg(mean_p=("p", "mean"),
                            mean_abs_p=("p", lambda s: s.abs().mean()),
                            consistent=("consistent", "mean"),
                            ceiling=("debiased_correct", "mean"))

# the gate
json.load(open(f"{run}/probes/gate.json"))

# layer sweep for one dataset
sw = pd.read_parquet(f"{run}/probes/judgebench/sweep.parquet")
sw[sw.model == "probe"].sort_values("spearman_row", ascending=False).head()

# the steering table and verdicts
tbl = pd.read_parquet(f"{run}/evaluate/steering_table.parquet")
tbl[tbl.condition == "steered"][["dataset", "direction", "mode", "layer", "alpha",
                                 "mean_abs_p", "mean_abs_c", "mean_abs_d", "pc", "accuracy"]]
json.load(open(f"{run}/evaluate/verdicts.json"))
```

Useful follow-ups:
- **Which items are most biased?** Join `targets` with `items.parquet` on `item_id` and sort by `abs(p)`, then read a few. This is the quickest sanity check that `p` is capturing something sensible.
- **Alpha curves for any setting:** filter `steering/results.parquet` by `direction`, `mode`, `layer`, then recompute `p` per `alpha` (it holds raw logits for every setting). The `alpha_curves` figure already does this.
- **Probe vs output baselines per layer:** pivot `sweep.parquet` on `layer` × `model` (the report's section 3 does this).
- **Per-subset breakdown:** `items.parquet` has `source` / `meta_split` (e.g. `alpacaeval-hard`, `mt-bench-med`, `gpt` / `claude`). Merge it into `targets` to see where bias concentrates.

Keys in `verdicts.json` and `selected.json` are `"<dataset>|<direction>|<seed>|<mode>"`.

---

## 11. Pitfalls, caveats and known limitations

**Interpretation**
- `p` and `c` are an exact additive decomposition of `d`, not a causal separation. If position effects interact with content (bias is stronger when the answers are close), `p` absorbs some of that.
- `p ≠ 0` on one item can be noise. Conclusions come from aggregates over grouped folds.
- **PF sign is opposite to `p`:** PF > 0 means recency, while `p > 0` means primacy.

**Statistical**
- Roughly 620 + 358 items against a `d_model` of 2–4k means the probes are heavily regularised, and the CIs are wide. The smoke config is far smaller still.
- Steering results are reported on only **three of five folds**. Selection is deliberately kept apart from reporting, at the cost of power.
- The gate is evaluated on JudgeBench alone, at one pre-chosen layer. A "better" layer found in the sweep does not change the gate.
- Selection minimises `|p|`, which margin compression can game. The `|c|`/`|d|` columns exist precisely to catch that, so read them every time.
- RS is computed for the *selected* non-random settings only. Random controls show NaN.

**Methodological scope**
- Steering touches the **last prompt token only**. An "all positions" variant is future work.
- A single judge model and a single prompt template per run. Template robustness needs a second extraction pass (supported by config, not run by default).
- Quantised models shift activations slightly, and the code treats precision as part of the run identity.
- The `end_first` / `end_second` activations are cached but unused in v1.

**Deviations from the written spec noticed while reading the code**
- The report adds `mean_abs_c` and `mean_abs_d` columns (added after the spec, in the latest commit) to expose margin compression.
- PF is reported as `pf` (global [−1, 1] bounds) and `pf_cond`, and the spec's "min-max normalised" wording is handled that way.
- `acc_gain` is computed and reported but isn't a required success criterion.
- Spec §8.3 names selection folds "1–2" and reporting "3–5" (1-indexed). In code these are folds `[0, 1]` and `[2, 3, 4]`, so the same split.

I haven't verified these by running anything. They come from reading the source.

---

## 12. Troubleshooting

| Message / symptom | Cause | Fix |
|---|---|---|
| `StaleRunError` | A stage marker was written under a different config hash | Use a new `name`, or `--force` |
| `StageOrderError` | An earlier stage isn't done for this config | Run the named earlier stage, or use `run` |
| `PrecisionMismatchError` | The loaded model/quant/dtype differs from what extract recorded | Re-run extract with `--force`, or use the recorded settings |
| `LayerSelectionError` | `--layers` empty, out of range, or missing the primary layer | Include the primary layer, or set `probe.primary_layer` |
| "only N label candidates are single tokens" | Tokenizer yields fewer than 10 usable labels | Provide `prompt.label_candidates` |
| `label_mass` warning / many drops | The model isn't replying with the label | Try the instruct variant, check the chat template, or adjust the template |
| "only K groups after drops; need ≥ n_splits" | `--limit` too small, or too many drops | Raise `data.limit` or lower `probe.n_splits` |
| "steer.alphas has no alpha != 0" | Grid only contains 0 | Add non-zero alphas |
| "no steering setting survives" | `layer_offsets` hit no extracted layer | Widen `--layers` or change offsets |
| `quant=... requires CUDA` | 4/8-bit requested without a GPU | Use `quant: none`, or a GPU runtime |
| Gated model download fails | No `HF_TOKEN` or licence not accepted | Accept the licence and export the token |

---

## 13. Glossary

| Term | Meaning |
|---|---|
| **Primacy / recency** | Bias toward the first / second slot |
| **`d`** | First-shown minus second-shown label logit, per run |
| **`p`** | `d1 + d2`: position-bias score, the probe target |
| **`c`** | `(d1 − d2)/2`: content preference for X |
| **`c_gold`**, **ceiling accuracy** | `c` signed toward gold; accuracy of a perfectly debiased judge |
| **`label_mass`** | Probability the model puts on the two label tokens combined |
| **PC** | Position consistency: same response wins in both orders |
| **PF** | Preference fairness (Shi et al.): PF > 0 means recency |
| **RS** | Repetition stability under T=1 sampling |
| **B1 / B2** | Output-only baselines the probe must beat |
| **Gate** | JudgeBench bootstrap test that the probe beats B1 and B2 |
| **Primary layer** | Pre-fixed layer (default `n_layers // 2`) used for the gate and gated steering |
| **OOF** | Out-of-fold prediction |
| **Selection / reporting folds** | Folds used to choose layer and alpha / folds used to report the steering effect |
| **Margin compression** | A "fix" that lowers `\|p\|` by shrinking all logit margins rather than removing bias |
| **Exploratory** | Steering run after a failed or skipped gate |
