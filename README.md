# probing-tests

Linear-probe experiments on LLM activations, built as Colab-ready notebooks.

| Notebook | Status | What it does |
|---|---|---|
| [`notebooks/01_truth_probes.ipynb`](notebooks/01_truth_probes.ipynb) | done | Replicates the Geometry of Truth true/false experiments with mean-difference (MM) and logistic-regression (LR) probes: a **detection** accuracy table and a **steering** table. |
| [`notebooks/02_judge_position_bias.ipynb`](notebooks/02_judge_position_bias.ipynb) | ready | Probes and steers position bias in a pairwise LLM judge (JudgeBench + RewardBench Chat) by running the `positional_probe` package stage by stage. See the [design spec](docs/superpowers/specs/2026-10-25-judge-position-bias-probe-design.md) and [`docs/open_questions.md`](docs/open_questions.md). |

## Running notebook 01

1. Open it in Colab (GitHub → Open notebook, or upload the file) and select a GPU runtime.
2. Accept the [Llama-2-13b license](https://huggingface.co/meta-llama/Llama-2-13b-hf) and add an `HF_TOKEN` Colab secret.
3. Run all cells. Results are also written to `results/*.csv`.

The model, probe layer and steering layers are set in the config cell. On GPUs under 40 GB the model loads in 4-bit automatically (`QUANT = "auto"`), which shifts activations slightly versus fp16.

## What the notebook reproduces

Design follows the ARENA 1.3.1 Linear Probes exercise and the Geometry of Truth paper: Llama-2-13b, probes trained on the layer-14 residual stream at the final period of each statement, and steering at layers 8–14 using the few-shot P(TRUE) − P(FALSE) metric.

- **Table 1:** in-distribution detection accuracy, probe × dataset.
- **Table 2:** cross-dataset generalization matrices, one per probe.
- **Table 3:** steering means and % predicted TRUE for none / add / subtract, on true and false statements.
- **Table 4:** natural indirect effect per probe direction.

The steering table includes two LR variants: weights in standardized space (what the ARENA notebook uses) and weights mapped back to raw activation space.

## Running the package

Notebook 02 is a thin wrapper around the `positional_probe` package, which you can also run from the command line.

```bash
pip install -e ".[dev]"      # add ".[quant]" for bitsandbytes (4-/8-bit loading on CUDA)
```

Requires `transformers>=4.56`. Tested with Python 3.12, torch 2.14.1 and transformers 5.20.2.

```bash
python -m positional_probe run      configs/<exp>.yaml   # all stages in order, then the report
python -m positional_probe extract  configs/<exp>.yaml
python -m positional_probe train    configs/<exp>.yaml   # probes, baselines, gate, generalization
python -m positional_probe steer    configs/<exp>.yaml
python -m positional_probe evaluate configs/<exp>.yaml   # repetition stability + steering metrics
python -m positional_probe report   runs/<name>/         # CPU-only; rebuild report.md and figures
```

Each stage skips itself if it is already done for the same config; pass `--force` to recompute. A stage refuses to run if an earlier stage is not done for the current config. Overrides: `--model`, `--limit N`, `--quant`, `--layers 8,12,16`, `--output-dir`. `--layers` must include the primary layer (`probe.primary_layer`, default `n_layers // 2`).

Configs: `configs/llama32_3b_smoke.yaml` (Llama-3.2-3B, 40 items per dataset), `configs/llama31_8b_judgebench_rewardbench.yaml` (Llama-3.1-8B, full data), `configs/tiny_test.yaml` (random-weight tiny model for tests). The Llama models are gated, so set `HF_TOKEN`.

Run folder (`runs/<name>/`, git-ignored):

```
config.yaml, metadata.json   # resolved config, model, quant, dtype, GPU, package version, git commit
items.parquet                # normalized items with X/Y and group_key
logits.parquet               # per item x run: label logits, label_mass, verdict
targets.parquet              # p, c, c_gold, consistency, dropped flag
activations/<position>/      # layer_XX.npy (fp16), plus activations/index.parquet
probes/<dataset>/            # table, sweep, oof and tertiles parquet, flags.json
probes/                      # gate.json, generalization.parquet
steering/                    # results.parquet (direction x mode x layer x alpha), selected.json
evaluate/                    # rs.json, steering_table.parquet, verdicts.json
report.md, figures/
```

Smoke test (about 15 seconds on CPU, downloads a 2-layer random model):

```bash
python -m positional_probe run configs/tiny_test.yaml --limit 12
```

Tests: `pytest -m "not network"` runs offline; plain `pytest` also runs the tests that download the tiny model from the Hub.
