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
from positional_probe.runs import RunDir

GEN_COLUMNS = ["item_id", "run", "setting", "engine", "text", "n_gen_tokens", "stop_reason", "hit_limit",
               "written_verdict"]


def encode(tokenizer, text, **kw):
    """Tokenize without doubling BOS: chat templates already put the BOS string in the text."""
    first = text[0] if isinstance(text, (list, tuple)) else text
    bos = getattr(tokenizer, "bos_token", None)
    has_bos = bool(bos) and first.startswith(bos)
    return tokenizer(text, add_special_tokens=not has_bos, **kw)


def prompt_table(cfg: Config, run: RunDir, tokenizer, max_len: int | None = None) -> pd.DataFrame:
    """Items with labels (written to items.parquet) rendered for both runs.

    Columns: item_id, run, prompt, n_prompt_tokens, too_long. `max_len` defaults to
    cfg.model.max_prompt_tokens; callers that know the model may lower it.
    """
    max_len = cfg.model.max_prompt_tokens if max_len is None else min(max_len, cfg.model.max_prompt_tokens)
    fallback = cfg.model.chat_template_fallback
    prefix = generation_prefix(tokenizer, fallback) + "Some reasoning." + STUB
    pool = build_label_pool(tokenizer, label_candidates(cfg), prefix)
    items = assign_labels(load_items(cfg), pool, rng(cfg, LABELS))
    items.to_parquet(run.file("items.parquet"))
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
            out = model.generate(**enc, max_new_tokens=max_new_tokens, pad_token_id=pad_id, **sampling)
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
        rows.append({"item_id": t.item_id, "run": t.run, "setting": setting, "engine": "hf", "text": text,
                     "n_gen_tokens": n, "stop_reason": reason, "hit_limit": hit,
                     "written_verdict": parse_written_verdict(raw, labels[t.item_id])})
    return rows


def run_generate(cfg: Config, run: RunDir, shard: tuple[int, int] | None = None) -> None:
    if shard is not None:
        raise NotImplementedError("sharded generation is implemented in Task 5")
    model, tokenizer, meta = load_model(cfg.model)
    run.write_metadata(meta.as_dict())
    max_len = getattr(model.config, "max_position_embeddings", None)
    table = prompt_table(cfg, run, tokenizer, max_len=max_len)
    items = pd.read_parquet(run.file("items.parquet"))
    labels = {r.item_id: (r.label_x, r.label_y) for r in items.itertuples()}
    keep = table[~table.too_long].reset_index(drop=True)
    g = cfg.generate

    outs = generate_hf(model, tokenizer, keep.prompt.tolist(), g.max_new_tokens, g.batch_size)
    rows = _rows(keep, labels, outs, "unsteered")

    gen = rng(cfg, SAMPLED)
    pool_ids = sorted(set(items[items.role == "pool"].item_id) & set(keep.item_id))
    n = min(cfg.eval.sampled_n, len(pool_ids))
    chosen = {pool_ids[i] for i in gen.choice(len(pool_ids), size=n, replace=False)}
    sub = keep[keep.item_id.isin(chosen)].reset_index(drop=True)
    for j in range(cfg.eval.sampled_k):
        outs = generate_hf(model, tokenizer, sub.prompt.tolist(), g.max_new_tokens, g.batch_size,
                           do_sample=True, temperature=cfg.eval.sampled_temperature,
                           seed=int(gen.integers(2**31)))
        rows += _rows(sub, labels, outs, f"sampled-{j}")
    pd.DataFrame(rows, columns=GEN_COLUMNS).to_parquet(run.file("generations.parquet"))
    run.mark_done("generate")
