"""Generate stage (vLLM engine): same prompts, labels and rows as the HF path, one engine per GPU.

`vllm` is imported only inside `_run_engine`, so this module imports without it installed.
"""
from __future__ import annotations

import pandas as pd

from positional_probe.config import Config
from positional_probe.generate import (
    GEN_COLUMNS, build_items, encode, model_max_len, prompt_table, sampled_selection)
from positional_probe.prompts import parse_written_verdict, truncate_generation
from positional_probe.runs import RunDir, _gpu_name
from positional_probe.shard import _write_parquet_atomic, merge_chunks, read_chunk_meta, shard_items, write_chunk

STAGE = "generate-vllm"  # chunk folder / worker stage name (the merged stage marker is still "generate")
CONTEXT_MARGIN = 64  # tokens of slack on top of max_prompt_tokens + max_new_tokens


def check_vllm_quant(cfg: Config) -> None:
    """The vLLM path loads unquantized weights, so it needs quant none (auto could resolve differently in HF)."""
    if cfg.model.quant != "none":
        raise ValueError(f"the vLLM engine loads unquantized weights; model.quant={cfg.model.quant!r} is "
                         "unsupported. Use quant none (--quant none) so HF extract loads the same weights")


def llm_kwargs(cfg: Config, model_config) -> dict:
    """vllm.LLM arguments. max_model_len covers the longest kept prompt plus the generation (plus a margin),
    capped by the model's own limit, so vLLM does not reserve KV cache for the full native context."""
    need = cfg.model.max_prompt_tokens + cfg.generate.max_new_tokens + CONTEXT_MARGIN
    cap = model_max_len(model_config)
    return {"model": cfg.model.name, "dtype": cfg.model.dtype, "max_model_len": need if cap is None else min(need, cap)}


def vllm_requests(table: pd.DataFrame, cfg: Config, sampled_ids: set[str] | None = None,
                  seed: int = 0) -> list[tuple[str, dict]]:
    """(prompt, SamplingParams kwargs): one greedy request per row of `table`, in order, then one sampled
    request per row whose item_id is in `sampled_ids` (n=sampled_k, T=sampled_temperature, `seed`).

    Prompt strings are used verbatim from `prompt_table`. Pure: no vllm needed.
    """
    sampled_ids = sampled_ids or set()
    base = {"max_tokens": cfg.generate.max_new_tokens}  # no stop strings: generate to EOS/limit like HF
    out = [(t.prompt, {"temperature": 0, **base}) for t in table.itertuples()]
    out += [(t.prompt, {"n": cfg.eval.sampled_k, "temperature": cfg.eval.sampled_temperature,
                        "seed": seed + i, **base})  # each sampled request has its own seed
            for i, t in enumerate(t for t in table.itertuples() if t.item_id in sampled_ids)]
    return out


def prompt_token_ids(tokenizer, prompts: list[str]) -> list[list[int]]:
    """BOS-aware ids, identical to what the HF path feeds the model (the template already holds the BOS)."""
    return [encode(tokenizer, p).input_ids for p in prompts]


def _completion_row(t, labels, comp, setting: str) -> dict:
    """One output row from a vLLM completion (text, token_ids, finish_reason), processed as the HF path does."""
    hit = comp.finish_reason == "length"
    text, reason = truncate_generation(comp.text, hit)
    return {"item_id": t.item_id, "run": t.run, "setting": setting, "engine": "vllm", "text": text,
            "n_gen_tokens": len(comp.token_ids), "stop_reason": reason, "hit_limit": hit,
            "written_verdict": parse_written_verdict(comp.text, labels[t.item_id])}


def _run_engine(cfg: Config, tokenizer, keep: pd.DataFrame, chosen: set[str], seed: int, labels,
                model_config) -> list[dict]:
    from vllm import LLM, SamplingParams  # deferred: only the engine path needs vllm

    llm = LLM(**llm_kwargs(cfg, model_config))
    reqs = vllm_requests(keep, cfg, chosen, seed)
    ids = prompt_token_ids(tokenizer, [p for p, _ in reqs])
    outputs = llm.generate([{"prompt_token_ids": i} for i in ids], [SamplingParams(**kw) for _, kw in reqs])
    rows_in = list(keep.itertuples())
    sub = [t for t in rows_in if t.item_id in chosen]
    rows = []
    for t, out in zip(rows_in, outputs[:len(rows_in)]):
        rows.append(_completion_row(t, labels, out.outputs[0], "unsteered"))
    for t, out in zip(sub, outputs[len(rows_in):]):
        for j, comp in enumerate(out.outputs):
            rows.append(_completion_row(t, labels, comp, f"sampled-{j}"))
    return rows


def run_generate_vllm(cfg: Config, run: RunDir, shard: tuple[int, int]) -> None:
    """One shard: greedy generations plus the sampled check for this shard's items, written as a chunk.

    The launcher wrote items.parquet (`prepare_generate`); the stage is marked done by the merge.
    """
    from transformers import AutoConfig, AutoTokenizer

    k, n = shard
    check_vllm_quant(cfg)
    tokenizer = AutoTokenizer.from_pretrained(cfg.model.name)
    items = build_items(cfg, tokenizer)
    model_config = AutoConfig.from_pretrained(cfg.model.name)
    max_len = model_max_len(model_config)
    table = prompt_table(cfg, run, tokenizer, max_len=max_len, items=items)
    labels = {r.item_id: (r.label_x, r.label_y) for r in items.itertuples()}
    keep = table[~table.too_long].reset_index(drop=True)
    chosen, gen = sampled_selection(cfg, items, keep)  # global, then filtered to this shard
    seed = int(gen.integers(2**31))
    per_item = keep.groupby("item_id").n_prompt_tokens.max()
    mine = set(shard_items(per_item.index.tolist(), per_item.tolist(), n, k))
    keep = keep[keep.item_id.isin(mine)].reset_index(drop=True)
    df = pd.DataFrame(_run_engine(cfg, tokenizer, keep, chosen, seed, labels, model_config), columns=GEN_COLUMNS)
    meta = {"model": cfg.model.name, "quant": cfg.model.quant, "dtype": cfg.model.dtype, "engine": "vllm",
            "config_hash": run.hash, "gpu": _gpu_name()}
    write_chunk(run, STAGE, k, n, df, meta)


def merge_generate_vllm(cfg: Config, run: RunDir, n: int) -> None:
    """Merge the n vLLM chunks (metadata-checked) into generations.parquet and mark `generate` done."""
    df = merge_chunks(run, STAGE, n)
    from transformers import AutoConfig

    mc = AutoConfig.from_pretrained(cfg.model.name)  # same metadata keys as the HF path (for check_precision)
    run.write_metadata({**read_chunk_meta(run, STAGE, 0, n), "n_layers": mc.num_hidden_layers,
                        "d_model": mc.hidden_size})
    _write_parquet_atomic(df[GEN_COLUMNS], run.file("generations.parquet"))
    run.mark_done("generate")
