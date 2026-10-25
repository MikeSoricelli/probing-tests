"""Extraction stage: label logits, label mass and residual-stream activations."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch

from positional_probe.config import LABELS, Config, LayerSelectionError, check_layers, rng
from positional_probe.data import load_items
from positional_probe.model import load_model
from positional_probe.prompts import (
    Rendered, assign_labels, build_label_pool, generation_prefix, label_candidates, render)
from positional_probe.runs import RunDir
from positional_probe.targets import compute_targets

POSITIONS = ("last", "end_first", "end_second")


@dataclass
class BatchOut:
    logit_x: np.ndarray
    logit_y: np.ndarray
    label_mass: np.ndarray
    acts: dict[str, np.ndarray]  # pos -> [B, n_layers, d_model] fp16


def encode(tokenizer, text, **kw):
    """Tokenize without doubling BOS: chat templates already put the BOS string in the text."""
    first = text[0] if isinstance(text, (list, tuple)) else text
    bos = getattr(tokenizer, "bos_token", None)
    has_bos = bool(bos) and first.startswith(bos)
    return tokenizer(text, add_special_tokens=not has_bos, **kw)


def _end_token_index(offsets: torch.Tensor, mask: torch.Tensor, char_end: int) -> int:
    """Index (padded frame) of the last real token whose character span ends at or before char_end."""
    ends = offsets[:, 1]
    ok = (mask.bool()) & (ends <= char_end) & (ends > 0)
    idx = torch.nonzero(ok).flatten()
    if len(idx) == 0:
        raise ValueError(f"no token ends at or before character {char_end}")
    return int(idx[-1])


@torch.inference_mode()
def extract_batch(model, tokenizer, rendered: list[Rendered], token_pairs: list[tuple[int, int]],
                  layers: list[int]) -> BatchOut:
    enc = encode(tokenizer, [r.text for r in rendered], return_tensors="pt", padding=True,
                 return_offsets_mapping=True)
    offsets = enc.pop("offset_mapping")
    mask = enc["attention_mask"]
    position_ids = (mask.cumsum(-1) - 1).clamp(min=0)
    dev = model.device
    n = len(rendered)
    pos_idx = torch.tensor(
        [[mask.shape[1] - 1, _end_token_index(offsets[i], mask[i], r.end_first),
          _end_token_index(offsets[i], mask[i], r.end_second)] for i, r in enumerate(rendered)],
        device=dev)  # [B, 3] in the padded frame, ordered as POSITIONS
    out = model(input_ids=enc["input_ids"].to(dev), attention_mask=mask.to(dev),
                position_ids=position_ids.to(dev), output_hidden_states=True, logits_to_keep=1)
    rows = torch.arange(n, device=dev)[:, None]
    hs = torch.stack([out.hidden_states[l + 1][rows, pos_idx] for l in layers], dim=2)  # [B, 3, L, D]
    hs = hs.float().cpu().numpy().astype(np.float16)
    last_logits = out.logits[:, -1].float()
    probs = torch.softmax(last_logits, dim=-1)
    tx = torch.tensor([p[0] for p in token_pairs], device=last_logits.device)
    ty = torch.tensor([p[1] for p in token_pairs], device=last_logits.device)
    r1 = torch.arange(n, device=last_logits.device)
    logit_x = last_logits[r1, tx].cpu().numpy()
    logit_y = last_logits[r1, ty].cpu().numpy()
    mass = (probs[r1, tx] + probs[r1, ty]).cpu().numpy()
    acts = {pos: hs[:, k] for k, pos in enumerate(POSITIONS)}
    return BatchOut(logit_x, logit_y, mass, acts)


def run_extract(cfg: Config, run: RunDir) -> None:
    if cfg.probe.layers is not None:  # fail before loading the model where the config alone decides
        check_layers(cfg.probe.layers, cfg.probe.primary_layer)
    model, tokenizer, meta = load_model(cfg.model)
    # Checked against the loaded model's depth before any forward pass.
    primary = cfg.probe.primary_layer if cfg.probe.primary_layer is not None else meta.n_layers // 2
    if not 0 <= primary < meta.n_layers:
        raise LayerSelectionError(f"primary layer {primary} outside the model's layers [0, {meta.n_layers})")
    layers = (check_layers(cfg.probe.layers, primary, meta.n_layers) if cfg.probe.layers is not None
              else list(range(meta.n_layers)))
    # Extract regenerates every precision-dependent artifact (and the CLI clears downstream markers),
    # so provenance is rewritten, never compared: a forced re-extract may change model, quant or config.
    run.write_metadata(meta.as_dict())

    prefix = generation_prefix(tokenizer, cfg.model.chat_template_fallback)
    pool = build_label_pool(tokenizer, label_candidates(cfg), prefix)
    items = assign_labels(load_items(cfg), pool, rng(cfg, LABELS))
    items.to_parquet(run.file("items.parquet"))

    max_len = min(cfg.model.max_prompt_tokens, model.config.max_position_embeddings)
    recs = []  # one per (item, run)
    for _, item in items.iterrows():
        for r in (1, 2):
            rend = render(item, r, tokenizer, cfg.prompt.template, cfg.model.chat_template_fallback)
            n = len(encode(tokenizer, rend.text).input_ids)
            recs.append({"item_id": item.item_id, "run": r, "rendered": rend, "n_tokens": n,
                         "pair": (int(item.token_x), int(item.token_y)), "too_long": n > max_len})
    keep = sorted((r for r in recs if not r["too_long"]), key=lambda r: r["n_tokens"])

    n_keep = len(keep)
    mm = {(pos, l): np.lib.format.open_memmap(
              run.file(f"activations/{pos}/layer_{l:02d}.npy"), mode="w+", dtype=np.float16,
              shape=(n_keep, meta.d_model))
          for pos in POSITIONS for l in layers}
    lx = np.full(len(recs), np.nan)
    ly = np.full(len(recs), np.nan)
    mass = np.full(len(recs), np.nan)
    pos_of = {(r["item_id"], r["run"]): i for i, r in enumerate(recs)}

    bs = cfg.model.batch_size
    for start in range(0, n_keep, bs):
        chunk = keep[start:start + bs]
        out = extract_batch(model, tokenizer, [r["rendered"] for r in chunk], [r["pair"] for r in chunk], layers)
        for j, r in enumerate(chunk):
            i = pos_of[(r["item_id"], r["run"])]
            lx[i], ly[i], mass[i] = out.logit_x[j], out.logit_y[j], out.label_mass[j]
        for pos in POSITIONS:
            for j_l, l in enumerate(layers):
                mm[(pos, l)][start:start + len(chunk)] = out.acts[pos][:, j_l]
    for m in mm.values():
        m.flush()

    pd.DataFrame({"row": range(n_keep), "item_id": [r["item_id"] for r in keep],
                  "run": [r["run"] for r in keep]}).to_parquet(run.file("activations/index.parquet"))
    logits = pd.DataFrame({
        "item_id": [r["item_id"] for r in recs], "run": [r["run"] for r in recs],
        "logit_x": lx, "logit_y": ly, "label_mass": mass,
        "n_tokens": [r["n_tokens"] for r in recs],
        "drop_reason": pd.Series(["too_long" if r["too_long"] else None for r in recs], dtype=object)})
    logits.to_parquet(run.file("logits.parquet"))
    compute_targets(logits, items, cfg.prompt.min_label_mass).to_parquet(run.file("targets.parquet"))
    run.mark_done("extract")
