"""Model loading with automatic quantization, and transformer-layer access."""
from __future__ import annotations

from dataclasses import dataclass

import torch

HEADROOM = 2.4  # multiplier on weight bytes: room for activations on long prompts


@dataclass(frozen=True)
class ModelMeta:
    name: str
    quant: str
    dtype: str
    n_layers: int
    d_model: int

    def as_dict(self) -> dict:
        return {"model": self.name, "quant": self.quant, "dtype": self.dtype,
                "n_layers": self.n_layers, "d_model": self.d_model}


def resolve_quant(quant: str, free_bytes: int | None, n_params: int) -> str:
    """Return `quant` unless it is "auto"; then pick the least aggressive mode that fits."""
    if quant != "auto":
        return quant
    if free_bytes is None:
        return "none"
    if free_bytes >= HEADROOM * 2 * n_params:
        return "none"
    if free_bytes >= HEADROOM * n_params:
        return "8bit"
    return "4bit"


def _count_params(name: str) -> int:
    """Parameter count from a meta-device skeleton (no weights downloaded or allocated)."""
    from accelerate import init_empty_weights
    from transformers import AutoConfig, AutoModelForCausalLM

    with init_empty_weights():
        skeleton = AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(name))
    return sum(p.numel() for p in skeleton.parameters())


def load_model(cfg):
    """Load (model, tokenizer, ModelMeta) for a ModelCfg. Left-padded tokenizer, eval mode."""
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    has_cuda = torch.cuda.is_available()
    if cfg.quant == "auto":
        free = torch.cuda.mem_get_info()[0] if has_cuda else None
        quant = resolve_quant("auto", free, _count_params(cfg.name) if has_cuda else 0)
    else:
        quant = cfg.quant
    if quant not in ("none", "8bit", "4bit"):
        raise ValueError(f"Unknown quant {quant!r}; expected auto, none, 8bit or 4bit")
    if quant != "none" and not has_cuda:
        raise ValueError(f"quant={quant!r} requires CUDA, but no CUDA device is available")

    dtype = getattr(torch, cfg.dtype)
    quant_cfg = {
        "none": None,
        "8bit": BitsAndBytesConfig(load_in_8bit=True),
        "4bit": BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=dtype),
    }[quant]

    tokenizer = AutoTokenizer.from_pretrained(cfg.name)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    kwargs = {"dtype": dtype, "quantization_config": quant_cfg}
    if has_cuda:
        kwargs["device_map"] = "auto"
    model = AutoModelForCausalLM.from_pretrained(cfg.name, **kwargs)
    model.config.pad_token_id = tokenizer.pad_token_id
    if getattr(model, "generation_config", None) is not None:
        model.generation_config.pad_token_id = tokenizer.pad_token_id
    model.eval()

    meta = ModelMeta(cfg.name, quant, cfg.dtype, len(get_layers(model)), model.config.hidden_size)
    return model, tokenizer, meta


def get_layers(model) -> torch.nn.ModuleList:
    for path in (("model", "layers"), ("transformer", "h")):
        obj = model
        for attr in path:
            obj = getattr(obj, attr, None)
            if obj is None:
                break
        else:
            return obj
    raise ValueError(f"Cannot find transformer layers on {type(model).__name__}")
