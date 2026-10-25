"""Steering mechanics: directions, delta vectors, and a cached final-token runner."""
from __future__ import annotations

import numpy as np
import torch

from positional_probe.model import get_layers


def ridge_direction(pipe) -> np.ndarray:
    """Probe direction in raw activation space: coef / scaler.scale_, unit length."""
    w = pipe[-1].coef_ / pipe[0].scale_
    return w / np.linalg.norm(w)


def mean_diff_direction(X: np.ndarray, y: np.ndarray, q: float = 0.25) -> np.ndarray:
    """Mean of rows with y >= the (1-q) quantile minus mean of rows with y <= the q quantile, unit length."""
    X, y = np.asarray(X), np.asarray(y)
    if len(y) == 0:
        raise ValueError("mean_diff_direction needs at least one row")
    top, bottom = y >= np.quantile(y, 1 - q), y <= np.quantile(y, q)
    if not top.any() or not bottom.any():
        raise ValueError("mean_diff_direction: empty top or bottom group")
    d = X[top].mean(axis=0) - X[bottom].mean(axis=0)
    return d / np.linalg.norm(d)


def random_directions(d: int, n: int, gen: np.random.Generator) -> np.ndarray:
    """n unit-length Gaussian directions, shape [n, d], float64."""
    R = gen.standard_normal((n, d)).astype(np.float64)
    return R / np.linalg.norm(R, axis=1, keepdims=True)


def projection_std(X: np.ndarray, u: np.ndarray) -> float:
    """s: standard deviation of the rows of X projected on u."""
    return float(np.std(np.asarray(X) @ np.asarray(u)))


def delta_vector(mode: str, alpha: float, s: float, u: np.ndarray, p_hat: float | None,
                 p_std: float | None) -> np.ndarray:
    """Vector subtracted from the residual stream: fixed alpha*s*u, or gated alpha*s*(p_hat/p_std)*u."""
    if mode == "fixed":
        return alpha * s * u
    if mode == "gated":
        if p_hat is None or p_std is None or p_std == 0:
            raise ValueError("gated mode needs p_hat and a non-zero p_std")
        return alpha * s * (p_hat / p_std) * u
    raise ValueError(f"Unknown steering mode {mode!r}; expected 'fixed' or 'gated'")


class PrefixCache:
    """KV cache of everything but the last prompt token, reusable across steering settings."""

    def __init__(self, cache, last_id: torch.Tensor, prefix_len: int):
        self.cache, self.last_id, self.prefix_len = cache, last_id, prefix_len

    @classmethod
    def build(cls, model, input_ids: torch.Tensor) -> "PrefixCache":
        input_ids = input_ids.to(model.device)
        with torch.no_grad():
            out = model(input_ids[:, :-1], use_cache=True)
        return cls(out.past_key_values, input_ids[:, -1:], input_ids.shape[1] - 1)

    def final_logits(self, model, layer: int | None, delta) -> torch.Tensor:
        """Last-token logits (float32, CPU, 1-D); subtracts `delta` from layer `layer`'s output if set."""
        handle = None
        if layer is not None:
            delta_t = torch.as_tensor(delta)

            def hook(_module, _inputs, output):
                h = output[0] if isinstance(output, tuple) else output
                h = h.clone()
                h[:, -1, :] -= delta_t.to(device=h.device, dtype=h.dtype)
                return (h,) + tuple(output[1:]) if isinstance(output, tuple) else h

            handle = get_layers(model)[layer].register_forward_hook(hook)
        try:
            with torch.no_grad():
                out = model(self.last_id, past_key_values=self.cache, use_cache=True, logits_to_keep=1)
        finally:
            if handle is not None:
                handle.remove()
            # transformers 5.x: crop takes a negative count of tokens to remove
            self.cache.crop(self.prefix_len - self.cache.get_seq_length())
        return out.logits[0, -1].float().cpu()
