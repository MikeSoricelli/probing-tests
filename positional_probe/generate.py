"""Generate stage (HF engine): unsteered reasoning generations plus the sampled check."""
from __future__ import annotations

import contextlib

import pandas as pd
import torch

from positional_probe.config import LABELS, SAMPLED, Config, rng
from positional_probe.data import load_items
from positional_probe.model import load_model
from positional_probe.prompts import (
    STUB, assign_labels, build_label_pool, generation_prefix, label_candidates, parse_written_verdict,
    render, truncate_generation)
from positional_probe.runs import RunDir, _gpu_name
from positional_probe.shard import _write_parquet_atomic, merge_chunks, read_chunk_meta, shard_items, write_chunk

GEN_COLUMNS = ["item_id", "run", "setting", "engine", "text", "n_gen_tokens", "stop_reason", "hit_limit",
               "written_verdict"]


def encode(tokenizer, text, **kw):
    """Tokenize without doubling BOS: chat templates already put the BOS string in the text."""
    first = text[0] if isinstance(text, (list, tuple)) else text
    bos = getattr(tokenizer, "bos_token", None)
    has_bos = bool(bos) and first.startswith(bos)
    return tokenizer(text, add_special_tokens=not has_bos, **kw)


def build_items(cfg: Config, tokenizer) -> pd.DataFrame:
    """Items with assigned labels (deterministic for a config and tokenizer)."""
    prefix = generation_prefix(tokenizer, cfg.model.chat_template_fallback) + "Some reasoning." + STUB
    pool = build_label_pool(tokenizer, label_candidates(cfg), prefix)
    return assign_labels(load_items(cfg), pool, rng(cfg, LABELS))


def prepare_generate(cfg: Config, run: RunDir) -> None:
    """Launcher side of a sharded run: write items.parquet once, before any worker starts."""
    from transformers import AutoTokenizer
    _write_parquet_atomic(build_items(cfg, AutoTokenizer.from_pretrained(cfg.model.name)),
                          run.file("items.parquet"))


def model_max_len(model_config) -> int | None:
    """The prompt-length cap the model imposes (shared by the HF and vLLM paths so too_long cannot drift)."""
    return getattr(model_config, "max_position_embeddings", None)


def prompt_table(cfg: Config, run: RunDir, tokenizer, max_len: int | None = None,
                 items: pd.DataFrame | None = None) -> pd.DataFrame:
    """Items with labels (written to items.parquet unless `items` is passed) rendered for both runs.

    Columns: item_id, run, prompt, n_prompt_tokens, too_long. `max_len` defaults to
    cfg.model.max_prompt_tokens; callers that know the model may lower it.
    """
    max_len = cfg.model.max_prompt_tokens if max_len is None else min(max_len, cfg.model.max_prompt_tokens)
    fallback = cfg.model.chat_template_fallback
    if items is None:
        items = build_items(cfg, tokenizer)
        _write_parquet_atomic(items, run.file("items.parquet"))
    rows = []
    for _, item in items.iterrows():
        for r in (1, 2):
            text = render(item, r, tokenizer, cfg.prompt.template, fallback).text
            n = len(encode(tokenizer, text).input_ids)
            rows.append({"item_id": item.item_id, "run": r, "prompt": text, "n_prompt_tokens": n,
                         "too_long": n > max_len})
    return pd.DataFrame(rows, columns=["item_id", "run", "prompt", "n_prompt_tokens", "too_long"])


def _eos_ids(model, tokenizer) -> set[int]:
    eos = getattr(model.generation_config, "eos_token_id", None)
    if eos is None:
        eos = tokenizer.eos_token_id
    return set(eos) if isinstance(eos, (list, tuple)) else ({eos} if eos is not None else set())


@torch.inference_mode()
def generate_hf(model, tokenizer, prompts: list[str], max_new_tokens: int, batch_size: int,
                hook_factory=None, do_sample: bool = False, temperature: float = 1.0,
                seed: int | None = None) -> list[tuple[str, int, bool]]:
    """(text, n_gen_tokens, hit_limit) per prompt, in input order.

    Prompts are length-sorted into batches. `hook_factory(batch_idx)` gets the batch's indices into
    `prompts` and may return a context manager wrapped around that batch's generate call.
    n_gen_tokens excludes the EOS token; hit_limit means max_new_tokens were produced without EOS.
    """
    if seed is not None:
        torch.manual_seed(seed)
    n_tok = [len(encode(tokenizer, p).input_ids) for p in prompts]
    order = sorted(range(len(prompts)), key=lambda i: (n_tok[i], i))
    eos = _eos_ids(model, tokenizer)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    sampling = ({"do_sample": True, "temperature": temperature, "top_p": 1.0, "top_k": 0} if do_sample
                else {"do_sample": False, "temperature": None, "top_p": None, "top_k": None})
    results: list[tuple[str, int, bool] | None] = [None] * len(prompts)
    for start in range(0, len(order), batch_size):
        idx = order[start:start + batch_size]
        enc = encode(tokenizer, [prompts[i] for i in idx], return_tensors="pt", padding=True).to(model.device)
        hook = hook_factory(list(idx)) if hook_factory is not None else None
        with hook if hook is not None else contextlib.nullcontext():
            out = model.generate(**enc, max_new_tokens=max_new_tokens, pad_token_id=pad_id, use_cache=True,
                                     **sampling)
        gen = out[:, enc["input_ids"].shape[1]:].cpu()
        for row, i in zip(gen, idx):
            ids = row.tolist()
            stop = next((k for k, t in enumerate(ids) if t in eos), None)
            body = ids if stop is None else ids[:stop]
            results[i] = (tokenizer.decode(body, skip_special_tokens=True), len(body),
                          stop is None and len(ids) >= max_new_tokens)
    return results  # type: ignore[return-value]


def _rows(table: pd.DataFrame, labels: dict[str, tuple[str, str]], outs, setting: str) -> list[dict]:
    rows = []
    for (_, t), (raw, n, hit) in zip(table.iterrows(), outs):
        text, reason = truncate_generation(raw, hit)
        # spec 5.2: hit_limit = truncated by the token limit, not by "Final verdict"
        rows.append({"item_id": t.item_id, "run": t.run, "setting": setting, "engine": "hf", "text": text,
                     "n_gen_tokens": n, "stop_reason": reason, "hit_limit": reason == "limit",
                     "written_verdict": parse_written_verdict(raw, labels[t.item_id])})
    return rows


def sampled_selection(cfg: Config, items: pd.DataFrame, keep: pd.DataFrame):
    """(chosen item ids, generator) for the sampled check.

    The selection is global (identical on every shard and for both engines); callers filter it to their
    shard afterwards, and draw per-sample seeds from the returned generator.
    """
    gen = rng(cfg, SAMPLED)
    pool_ids = sorted(set(items[items.role == "pool"].item_id) & set(keep.item_id))
    n_chosen = min(cfg.eval.sampled_n, len(pool_ids))
    chosen = {pool_ids[i] for i in gen.choice(len(pool_ids), size=n_chosen, replace=False)}
    return chosen, gen


def run_generate(cfg: Config, run: RunDir, shard: tuple[int, int] | None = None) -> None:
    """Greedy generations for every kept prompt plus the sampled check.

    With shard=(k, n) only shard k's items (both runs, and their sampled rows) are generated and written
    as a chunk; the generate stage is marked done by `merge_generate`, not here.
    """
    model, tokenizer, meta = load_model(cfg.model)
    if shard is None:
        run.write_metadata(meta.as_dict())
    max_len = model_max_len(model.config)
    if shard is None:
        table = prompt_table(cfg, run, tokenizer, max_len=max_len)
        items = pd.read_parquet(run.file("items.parquet"))
    else:  # the launcher wrote items.parquet; workers only recompute it in memory
        items = build_items(cfg, tokenizer)
        table = prompt_table(cfg, run, tokenizer, max_len=max_len, items=items)
    labels = {r.item_id: (r.label_x, r.label_y) for r in items.itertuples()}
    keep = table[~table.too_long].reset_index(drop=True)
    g = cfg.generate

    chosen, gen = sampled_selection(cfg, items, keep)
    if shard is not None:
        k, n = shard
        per_item = keep.groupby("item_id").n_prompt_tokens.max()
        mine = set(shard_items(per_item.index.tolist(), per_item.tolist(), n, k))
        keep = keep[keep.item_id.isin(mine)].reset_index(drop=True)

    outs = generate_hf(model, tokenizer, keep.prompt.tolist(), g.max_new_tokens, g.batch_size)
    rows = _rows(keep, labels, outs, "unsteered")
    sub = keep[keep.item_id.isin(chosen)].reset_index(drop=True)
    for j in range(cfg.eval.sampled_k):
        seed = int(gen.integers(2**31))
        outs = generate_hf(model, tokenizer, sub.prompt.tolist(), g.max_new_tokens, g.batch_size,
                           do_sample=True, temperature=cfg.eval.sampled_temperature, seed=seed)
        rows += _rows(sub, labels, outs, f"sampled-{j}")
    df = pd.DataFrame(rows, columns=GEN_COLUMNS)
    if shard is None:
        df.to_parquet(run.file("generations.parquet"))
        run.mark_done("generate")
    else:
        write_chunk(run, "generate", k, n, df, {**meta.as_dict(), "engine": "hf", "config_hash": run.hash,
                                                "gpu": _gpu_name()})


def model_dims(name: str) -> dict:
    """n_layers and d_model from the model config (chunk sidecars do not carry them)."""
    from transformers import AutoConfig

    mc = AutoConfig.from_pretrained(name)
    return {"n_layers": mc.num_hidden_layers, "d_model": mc.hidden_size}


def merge_generate(cfg: Config, run: RunDir, n: int) -> None:
    """Merge the n generate chunks (metadata-checked) into generations.parquet and mark the stage done."""
    df = merge_chunks(run, "generate", n)
    run.write_metadata({**read_chunk_meta(run, "generate", 0, n), **model_dims(cfg.model.name)})
    _write_parquet_atomic(df[GEN_COLUMNS], run.file("generations.parquet"))
    run.mark_done("generate")
