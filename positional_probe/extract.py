"""Extraction stage: teacher-forced readout of the label logits and activations at `pre` and `readout`.

Every generation is replayed as prompt + truncated reasoning + stub; the label logits are read at the
last token and activations at the last prompt token (`pre`) and the last token (`readout`).
"""
from __future__ import annotations

import contextlib
import shutil
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from positional_probe.config import Config, LayerSelectionError, check_layers
from positional_probe.generate import encode, model_max_len, prompt_table
from positional_probe.model import load_model
from positional_probe.prompts import STUB
from positional_probe.runs import RunDir, _gpu_name
from positional_probe.shard import _write_parquet_atomic, merge_chunks, read_chunk_meta, shard_items, write_chunk
from positional_probe.targets import compute_targets
from positional_probe.yield_check import mask_test_labels

POSITIONS = ("pre", "readout")
STAGE = "extract"
LOGIT_COLUMNS = ["item_id", "run", "setting", "logit_x", "logit_y", "label_mass", "n_prompt_tokens",
                 "reasoning_tokens", "hit_limit", "stop_reason", "written_verdict", "written_agrees",
                 "drop_reason"]


@dataclass
class BatchOut:
    logit_x: np.ndarray
    logit_y: np.ndarray
    label_mass: np.ndarray
    acts: dict[str, np.ndarray]  # pos -> [B, n_layers, d_model] fp16
    n_prompt_tokens: np.ndarray
    reasoning_tokens: np.ndarray  # continuation tokens minus the stub's own tokens


@torch.inference_mode()
def extract_batch(model, tokenizer, prompts: list[str], continuations: list[str],
                  token_pairs: list[tuple[int, int]], layers: list[int], hook_factory=None,
                  batch_size: int | None = None, names: list[str] | None = None) -> BatchOut:
    """Readout of prompt + continuation (continuation = truncated reasoning + STUB) for each pair of inputs.

    Token ids are the prompt's ids followed by the continuation's own ids (never a re-tokenized join).
    Inputs are length-sorted into batches of `batch_size` (default: all at once) and left-padded with
    position ids from the attention mask. `hook_factory(batch_idx, pre_idx)` gets the batch's indices
    into the input lists and the LongTensor of `pre` positions in the padded frame, and may return a
    context manager wrapped around that batch's forward pass. Results are in input order.
    """
    n = len(prompts)
    names = names or [f"input {i}" for i in range(n)]
    limit = getattr(model.config, "max_position_embeddings", None)
    stub_n = len(tokenizer(STUB, add_special_tokens=False).input_ids)
    p_ids = [encode(tokenizer, p).input_ids for p in prompts]
    c_ids = [tokenizer(c, add_special_tokens=False).input_ids for c in continuations]
    for i in range(n):
        if limit is not None and len(p_ids[i]) + len(c_ids[i]) > limit:
            raise ValueError(f"readout sequence for {names[i]} has {len(p_ids[i]) + len(c_ids[i])} tokens, "
                             f"over the model's max_position_embeddings ({limit}); it is never truncated")
    total = [len(p) + len(c) for p, c in zip(p_ids, c_ids)]
    order = sorted(range(n), key=lambda i: (total[i], i))
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    dev = model.device
    d_model = model.config.hidden_size
    res = {"lx": np.zeros(n), "ly": np.zeros(n), "mass": np.zeros(n),
           "acts": {pos: np.zeros((n, len(layers), d_model), dtype=np.float16) for pos in POSITIONS}}
    step = batch_size or max(n, 1)
    for start in range(0, n, step):
        idx = order[start:start + step]
        width = max(total[i] for i in idx)
        ids = torch.full((len(idx), width), pad_id, dtype=torch.long)
        mask = torch.zeros((len(idx), width), dtype=torch.long)
        for j, i in enumerate(idx):
            ids[j, width - total[i]:] = torch.tensor(p_ids[i] + c_ids[i])
            mask[j, width - total[i]:] = 1
        pre = torch.tensor([width - total[i] + len(p_ids[i]) - 1 for i in idx], dtype=torch.long)
        position_ids = (mask.cumsum(-1) - 1).clamp(min=0)
        hook = hook_factory(list(idx), pre) if hook_factory is not None else None
        with hook if hook is not None else contextlib.nullcontext():
            out = model(input_ids=ids.to(dev), attention_mask=mask.to(dev), position_ids=position_ids.to(dev),
                        output_hidden_states=True, logits_to_keep=1)
        rows = torch.arange(len(idx), device=dev)
        for pos, where in (("pre", pre.to(dev)), ("readout", torch.full_like(pre, width - 1).to(dev))):
            hs = torch.stack([out.hidden_states[l + 1][rows, where] for l in layers], dim=1)
            res["acts"][pos][idx] = hs.float().cpu().numpy().astype(np.float16)
        last = out.logits[:, -1].float()
        probs = torch.softmax(last, dim=-1)
        tx = torch.tensor([token_pairs[i][0] for i in idx], device=last.device)
        ty = torch.tensor([token_pairs[i][1] for i in idx], device=last.device)
        res["lx"][idx] = last[rows, tx].cpu().numpy()
        res["ly"][idx] = last[rows, ty].cpu().numpy()
        res["mass"][idx] = (probs[rows, tx] + probs[rows, ty]).cpu().numpy()
    return BatchOut(res["lx"], res["ly"], res["mass"], res["acts"],
                    np.array([len(p) for p in p_ids]), np.array([len(c) - stub_n for c in c_ids]))


def _load_inputs(cfg: Config, run: RunDir, tokenizer, model):
    for name in ("items.parquet", "generations.parquet"):
        if not run.path.joinpath(name).exists():
            raise FileNotFoundError(f"{run.path / name} is missing; run the generate stage first")
    items = pd.read_parquet(run.file("items.parquet"))
    gens = pd.read_parquet(run.file("generations.parquet"))
    table = prompt_table(cfg, run, tokenizer, max_len=model_max_len(model.config), items=items)
    return items, gens, table


def _agrees(written, lx, ly, label_x, label_y):
    if written is None or (isinstance(written, float) and np.isnan(written)):
        return None
    return bool(written == (label_x if lx > ly else label_y))


def run_extract(cfg: Config, run: RunDir, shard: tuple[int, int] | None = None) -> None:
    """Teacher-forced readout for every generation; writes logits, activations and targets.

    With shard=(k, n) only shard k's items are processed and written as chunk files under
    shards/extract/; the stage is marked done by `merge_extract`, not here.
    """
    if cfg.probe.layers is not None:  # fail before loading the model where the config alone decides
        check_layers(cfg.probe.layers, cfg.probe.primary_layer)
    model, tokenizer, meta = load_model(cfg.model)
    primary = cfg.probe.primary_layer if cfg.probe.primary_layer is not None else meta.n_layers // 2
    if not 0 <= primary < meta.n_layers:
        raise LayerSelectionError(f"primary layer {primary} outside the model's layers [0, {meta.n_layers})")
    layers = (check_layers(cfg.probe.layers, primary, meta.n_layers) if cfg.probe.layers is not None
              else list(range(meta.n_layers)))
    items, gens, table = _load_inputs(cfg, run, tokenizer, model)
    run.check_precision(meta.as_dict())  # generate recorded the metadata; extract never rewrites it
    if shard is not None:
        k, n = shard
        per_item = table.groupby("item_id").n_prompt_tokens.max()
        mine = set(shard_items(per_item.index.tolist(), per_item.tolist(), n, k))
        table = table[table.item_id.isin(mine)].reset_index(drop=True)
        items = items[items.item_id.isin(mine)]
    labels = items.set_index("item_id")[["label_x", "label_y", "token_x", "token_y"]]
    prompts = table.set_index(["item_id", "run"])

    gens = gens[gens.item_id.isin(set(table.item_id))].reset_index(drop=True)
    uns = gens[gens.setting == "unsteered"]
    kept = table[~table.too_long]
    absent = set(zip(kept.item_id, kept.run)) - set(zip(uns.item_id, uns.run))
    if absent:
        raise ValueError(f"generations.parquet has no unsteered row for {sorted(absent)[:3]}; "
                         "re-run the generate stage")
    # Unsteered rows follow the prompt table (so the index and shard concatenation are deterministic).
    uns = uns.set_index(["item_id", "run"]).loc[list(zip(kept.item_id, kept.run))].reset_index()
    todo = pd.concat([uns, gens[gens.setting != "unsteered"]], ignore_index=True)
    n_uns = len(uns)

    out = BatchOut(*(np.zeros(len(todo)) for _ in range(3)), {}, np.zeros(len(todo), int), np.zeros(len(todo), int))
    act_dir = (run.path / "shards" / STAGE / f"shard_{shard[0]:02d}-of-{shard[1]:02d}" if shard
               else run.path / "activations")
    shutil.rmtree(act_dir, ignore_errors=True)
    for pos in POSITIONS:
        (act_dir / pos).mkdir(parents=True, exist_ok=True)
    mm = {(pos, l): np.lib.format.open_memmap(
              act_dir / pos / f"layer_{l:02d}.npy", mode="w+", dtype=np.float16, shape=(n_uns, meta.d_model))
          for pos in POSITIONS for l in layers}

    bs = cfg.model.batch_size
    order = sorted(range(len(todo)), key=lambda i: prompts.loc[(todo.item_id[i], todo.run[i]), "n_prompt_tokens"])
    for start in range(0, len(order), bs):
        chunk = order[start:start + bs]
        rows = todo.iloc[chunk]
        res = extract_batch(
            model, tokenizer, [prompts.loc[(r.item_id, r.run), "prompt"] for r in rows.itertuples()],
            [r.text + STUB for r in rows.itertuples()],
            [(int(labels.token_x[r.item_id]), int(labels.token_y[r.item_id])) for r in rows.itertuples()],
            layers, names=[f"item {r.item_id} run {r.run}" for r in rows.itertuples()])
        out.logit_x[chunk], out.logit_y[chunk], out.label_mass[chunk] = res.logit_x, res.logit_y, res.label_mass
        out.n_prompt_tokens[chunk], out.reasoning_tokens[chunk] = res.n_prompt_tokens, res.reasoning_tokens
        for j, i in enumerate(chunk):
            if i < n_uns:  # sampled rows carry logits only
                for pos in POSITIONS:
                    for j_l, l in enumerate(layers):
                        mm[(pos, l)][i] = res.acts[pos][j, j_l]
    for m in mm.values():
        m.flush()
    index = pd.DataFrame({"row": range(n_uns), "item_id": uns.item_id.to_numpy(), "run": uns.run.to_numpy()})
    index.to_parquet(act_dir / "index.parquet")

    drops = table[table.too_long].assign(setting="unsteered", drop_reason="too_long")
    drops = drops[["item_id", "run", "setting", "n_prompt_tokens", "drop_reason"]]
    agrees = [_agrees(r.written_verdict, lx, ly, labels.label_x[r.item_id], labels.label_y[r.item_id])
              for r, lx, ly in zip(todo.itertuples(), out.logit_x, out.logit_y)]
    done = pd.DataFrame({
        "item_id": todo.item_id, "run": todo.run, "setting": todo.setting,
        "logit_x": out.logit_x, "logit_y": out.logit_y, "label_mass": out.label_mass,
        "n_prompt_tokens": out.n_prompt_tokens, "reasoning_tokens": out.reasoning_tokens,
        "hit_limit": todo.hit_limit, "stop_reason": todo.stop_reason, "written_verdict": todo.written_verdict,
        "written_agrees": agrees, "drop_reason": pd.Series([None] * len(todo), dtype=object)})
    logits = pd.concat([done, drops], ignore_index=True)
    logits["reasoning_tokens"] = logits.reasoning_tokens.astype("Int64")
    for col in ("hit_limit", "written_agrees"):
        logits[col] = logits[col].astype("boolean")
    logits = logits[LOGIT_COLUMNS]

    if shard is None:
        _finish(cfg, run, logits, pd.read_parquet(run.file("items.parquet")))
    else:
        write_chunk(run, STAGE, shard[0], shard[1], logits,
                    {**meta.as_dict(), "engine": "hf", "config_hash": run.hash, "gpu": _gpu_name()})


def _finish(cfg: Config, run: RunDir, logits: pd.DataFrame, items: pd.DataFrame) -> None:
    _write_parquet_atomic(logits, run.file("logits.parquet"))
    targets = compute_targets(logits, items, cfg.quality)
    if cfg.data.sample == "yield":  # JudgeBench labels are never shown before the probe is fixed (spec 10)
        targets = mask_test_labels(targets)
    targets.to_parquet(run.file("targets.parquet"))
    run.mark_done(STAGE)


def merge_extract(cfg: Config, run: RunDir, n: int) -> None:
    """Merge the n extract chunks: logits, activation files (shard order) and index; targets; mark done."""
    logits = merge_chunks(run, STAGE, n)
    read_chunk_meta(run, STAGE, 0, n)
    shard_dirs = [run.path / "shards" / STAGE / f"shard_{k:02d}-of-{n:02d}" for k in range(n)]
    index = pd.concat([pd.read_parquet(d / "index.parquet") for d in shard_dirs], ignore_index=True)
    index["row"] = range(len(index))
    for f in sorted(shard_dirs[0].glob("*/layer_*.npy")):
        rel = f.relative_to(shard_dirs[0])
        parts = [np.load(d / rel, mmap_mode="r") for d in shard_dirs]
        merged = np.lib.format.open_memmap(run.file(f"activations/{rel}"), mode="w+", dtype=np.float16,
                                           shape=(len(index), parts[0].shape[1]))
        at = 0
        for p in parts:
            merged[at:at + len(p)] = p
            at += len(p)
        merged.flush()
    index.to_parquet(run.file("activations/index.parquet"))
    _finish(cfg, run, logits, pd.read_parquet(run.file("items.parquet")))
