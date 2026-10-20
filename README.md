# probing-tests

Linear-probe experiments on LLM activations, built as Colab-ready notebooks.

| Notebook | Status | What it does |
|---|---|---|
| [`notebooks/01_truth_probes.ipynb`](notebooks/01_truth_probes.ipynb) | done | Replicates the Geometry of Truth true/false experiments with mean-difference (MM) and logistic-regression (LR) probes: a **detection** accuracy table and a **steering** table. |
| `notebooks/02_judge_position_bias.ipynb` | planned | Proof of concept: probing for positional bias in LLM judges. See [`docs/open_questions.md`](docs/open_questions.md). |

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
