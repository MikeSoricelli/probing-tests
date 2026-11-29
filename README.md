# probing-tests

Linear-probe experiments on LLM activations, built as Colab-ready notebooks.

| Notebook | Status | What it does |
|---|---|---|
| [`notebooks/01_truth_probes.ipynb`](notebooks/01_truth_probes.ipynb) | done | Replicates the Geometry of Truth true/false experiments with mean-difference (MM) and logistic-regression (LR) probes: a **detection** accuracy table and a **steering** table. |
| [`notebooks/02_judge_position_bias.ipynb`](notebooks/02_judge_position_bias.ipynb) | ready | Probes and steers position bias in a pairwise LLM judge (RewardBench / MT-Bench pool, JudgeBench test set) by running the `positional_probe` package stage by stage. See the [v2 design spec](docs/superpowers/specs/2026-11-27-judge-position-bias-v2-design.md) and [`docs/open_questions.md`](docs/open_questions.md). |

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
pip install -e ".[dev]"      # add ".[quant]" for bitsandbytes; ".[vllm]" for vLLM generation (GPU box only)
```

Requires `transformers>=4.56`. Tested with Python 3.12, torch 2.14.1 and transformers 5.20.2.

### Commands

```bash
python -m positional_probe run      configs/<exp>.yaml   # all stages in order, then the report
python -m positional_probe run      configs/<exp>.yaml --stop-after train   # stop after a stage; the report is still built
python -m positional_probe generate configs/<exp>.yaml   # greedy reasoning in both orders (HF engine)
python -m positional_probe extract  configs/<exp>.yaml   # readout pass: logits, activations, targets
python -m positional_probe train    configs/<exp>.yaml   # probes, baselines, gate, diagnostics, generalization
python -m positional_probe steer    configs/<exp>.yaml   # steering sweep + selection
python -m positional_probe evaluate configs/<exp>.yaml   # success verdicts + sampled check
python -m positional_probe yield-check  configs/<exp>.yaml [--engine vllm] [--gpus N]   # phase-1 yield check
python -m positional_probe generate-vllm configs/<exp>.yaml --gpus 4    # vLLM generation, one engine per GPU
python -m positional_probe report   runs/<name>/         # CPU-only; rebuild report.md and figures
```

Stages in order: `generate`, `extract`, `train`, `steer`, `evaluate`. Each skips itself if it is already done for the same config; pass `--force` to recompute. A stage refuses to run if an earlier stage is not done for the current config, and re-running a stage invalidates the later ones.

Flags:

- Overrides: `--model`, `--limit N`, `--quant`, `--layers 8,12,16`, `--output-dir`. `--layers` must include the primary layer (`probe.primary_layer`, default `n_layers // 2`).
- `--engine {hf,vllm}` overrides `generate.engine`. With `vllm`, `run` and `generate` use the vLLM path. `generate-vllm` errors unless the resolved engine is `vllm`. Switching engines changes the config hash, so downstream stages are invalidated.
- `--gpus N` shards the GPU stages over N worker processes, one per GPU (`generate`, `generate-vllm`, `extract`, `steer`, `yield-check`, and `run`, which shards those stages and runs `train` and `evaluate` in-process). Each worker writes chunks under `shards/`; a merge step refuses missing or mismatched shards, and re-running redoes only the missing ones. `train` and `evaluate` reject `--gpus > 1`.
- `--stop-after <stage>` (on `run`) stops after that stage.

Failures that are expected in normal use (stale run folder, wrong stage order, precision mismatch, bad `--layers`, a source over the drop budget, a failed shard) print `error: ...` and exit with code 1. `yield-check` exits 2 if any stop reason fires.

### Configs

| Config | Use |
|---|---|
| `configs/llama32_3b_smoke.yaml` | Llama-3.2-3B, 40 items per dataset, small yield and steering sets. Debugging only; results are not findings. |
| `configs/llama32_3b_v2.yaml` | Llama-3.2-3B with full v2 sizes (phase-1 yield check and phase-2 on real sizes). |
| `configs/llama31_8b_v2.yaml` | Llama-3.1-8B, `quant: none`, bf16: the real run. |
| `configs/tiny_test.yaml` | Random-weight tiny model for tests. Relaxes the quality gate (`min_label_mass`, `drop_budget`, `eps`) because a random model never passes it. |

The Llama models are gated, so set `HF_TOKEN`.

### Memory note

Extraction keeps all layers' hidden states for every forward pass. On cards under 48 GB keep `model.batch_size` small (the 3B smoke config uses 4; lower it if you run out of memory).

### Owner checkpoints

- **A: 3B yield check.** `python -m positional_probe yield-check configs/llama32_3b_v2.yaml`. Read `runs/llama32_3b_v2-yield/yield.md`; stop if the command exits 2.
- **B: 3B phases 1-2.** `python -m positional_probe run configs/llama32_3b_v2.yaml --stop-after train`, then read `report.md` (data, labels, probe sweep, gate, diagnostics, generalization).
- **C: 8B on RunPod with 4 GPUs.**
  1. `python -m positional_probe yield-check configs/llama31_8b_v2.yaml --engine vllm --gpus 4`. Share `yield.md`; stop if it exits 2.
  2. `python -m positional_probe generate-vllm configs/llama31_8b_v2.yaml --engine vllm --gpus 4`
  3. `python -m positional_probe run configs/llama31_8b_v2.yaml --gpus 4 --engine vllm` (generation is already done, so it continues from `extract`). Share `report.md`.

### Run folder

`runs/<name>/` (git-ignored); `yield-check` uses `runs/<name>-yield/`.

```
config.yaml, metadata.json   # resolved config, model, quant, dtype, GPU, package version, git commit
items.parquet                # normalized items with X/Y, role (pool/test) and group_key
generations.parquet          # text, token counts, truncation reason per item x run x setting
shards/                      # per-worker chunks and metadata for --gpus runs (merged, then kept for reruns)
logits.parquet               # per item x run: label logits, label_mass, reasoning stats
targets.parquet              # d1, d2, p, c, c_gold, consistency, per-run labels, slot, drop reason
activations/<position>/      # layer_XX.npy (fp16) for pre and readout, plus activations/index.parquet
probes/                      # gate.json, sweep.json, diagnostics.json, generalization.json,
                             #   pool_table.parquet, oof_*.parquet, fold_*/final_* probe files
steering/                    # selection/ and results_select.parquet, selection.parquet, selected.json,
                             #   report_pool/, report_test/, results.parquet
evaluate/                    # table.parquet, verdicts.json
yield.json, yield.md         # yield-check runs only
stages/                      # *.done markers
report.md, figures/
```

Smoke test (about 20 seconds on CPU, downloads a 2-layer random model):

```bash
python -m positional_probe run configs/tiny_test.yaml
```

Tests: `pytest -m "not gpu"` runs everything that works without a CUDA GPU (it downloads the tiny model from the Hub); add `-m "not network and not gpu"` to stay offline.
