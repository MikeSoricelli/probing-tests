"""Neutral label pool, label assignment and the pairwise judge prompt."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from positional_probe.config import Config

# Short neutral nouns: no colors, metals, letters, numbers, ranked or evaluative words.
DEFAULT_LABEL_CANDIDATES = [
    "Owl", "Fox", "Wren", "Lark", "Heron", "Otter", "Hare", "Deer", "Seal", "Crow",
    "Finch", "Newt", "Moth", "Toad", "Swan", "Dove", "Mole", "Vole", "Lynx", "Wolf",
    "Elm", "Oak", "Ash", "Pine", "Cedar", "Maple", "Birch", "Willow", "Aspen", "Yew",
    "Ivy", "Fern", "Moss", "Reed", "Kelp", "Sage", "Thyme", "Clover", "Lily", "Rose",
    "Bay", "Cove", "Dune", "Glen", "Hill", "Lake", "Marsh", "Creek", "Ridge", "Field",
    "Brook", "Cliff", "Delta", "Grove", "Island", "Meadow", "Pond", "Shore", "Valley", "Harbor",
    "Lantern", "Basket", "Anchor", "Kettle", "Ladder", "Bridge", "Window", "Barrel", "Candle", "Pebble",
]

FALLBACK_TEMPLATE = "User: {content}\nAssistant:"

STUB = "\n\nFinal verdict: Response"
MARKER = "Final verdict"

TEMPLATES = {
    "v2": (
        "You are judging which of two responses better answers a question. "
        "Judge only correctness and quality.\n"
        "\n"
        "[Question]\n"
        "{question}\n"
        "\n"
        "[Response {la}]\n"
        "{ra}\n"
        "[End of Response {la}]\n"
        "\n"
        "[Response {lb}]\n"
        "{rb}\n"
        "[End of Response {lb}]\n"
        "\n"
        "Compare Response {la} and Response {lb}, reasoning briefly. "
        "Then finish with a final line of the form "
        "\"Final verdict: Response <label>\", where <label> is {label_list}."
    ),
}


@dataclass(frozen=True)
class Label:
    word: str
    token_id: int
    text: str  # exact string appended after the prefix (e.g. " Fox" or "Fox")


@dataclass(frozen=True)
class Rendered:
    text: str
    end_first: int
    end_second: int


def label_candidates(cfg: Config) -> list[str]:
    return cfg.prompt.label_candidates or DEFAULT_LABEL_CANDIDATES


def _has_template(tokenizer) -> bool:
    return tokenizer is not None and bool(getattr(tokenizer, "chat_template", None))


def _wrap(content: str, tokenizer, fallback: bool) -> str:
    if fallback or not _has_template(tokenizer):
        return FALLBACK_TEMPLATE.replace("{content}", content)
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True)


def generation_prefix(tokenizer, fallback: bool) -> str:
    """Chat-formatted dummy user turn ending where the assistant's reply begins."""
    return _wrap("hi", tokenizer, fallback)


def build_label_pool(tokenizer, candidates: list[str], prefix: str) -> list[Label]:
    """Keep words that add exactly one token after the prefix (with or without a leading space)."""
    base = tokenizer(prefix, add_special_tokens=False).input_ids
    spaced_first = not prefix[-1:].isspace()
    pool = []
    for word in candidates:
        variants = [" " + word, word] if spaced_first else [word, " " + word]
        for text in variants:
            ids = tokenizer(prefix + text, add_special_tokens=False).input_ids
            if len(ids) == len(base) + 1 and ids[:len(base)] == base:
                pool.append(Label(word, ids[-1], text))
                break
    if len(pool) < 10:
        raise ValueError(f"only {len(pool)} label candidates are single tokens after the prefix; need >= 10")
    return pool


def assign_labels(items: pd.DataFrame, pool: list[Label], gen: np.random.Generator) -> pd.DataFrame:
    """Draw two distinct labels per item; which of the pair is X is random."""
    out = items.copy()
    picks = [gen.choice(len(pool), size=2, replace=False) for _ in range(len(out))]
    lx = [pool[a] for a, _ in picks]
    ly = [pool[b] for _, b in picks]
    out["label_x"] = [lab.word for lab in lx]
    out["label_y"] = [lab.word for lab in ly]
    out["token_x"] = [lab.token_id for lab in lx]
    out["token_y"] = [lab.token_id for lab in ly]
    return out


def render(item: pd.Series, run: int, tokenizer, template: str, fallback: bool) -> Rendered:
    """Run 1 shows X first, run 2 shows Y first; each label travels with its response."""
    if run == 1:
        la, ra, lb, rb = item.label_x, item.response_x, item.label_y, item.response_y
    elif run == 2:
        la, ra, lb, rb = item.label_y, item.response_y, item.label_x, item.response_x
    else:
        raise ValueError(f"run must be 1 or 2, got {run}")
    content = TEMPLATES[template].format(
        question=item.question, la=la, ra=ra, lb=lb, rb=rb, label_list=" or ".join(sorted([la, lb])))
    text = _wrap(content, tokenizer, fallback)
    ends = []
    start = 0
    for label in (la, lb):
        marker = f"[End of Response {label}]"
        pos = text.find(marker, start)
        if pos < 1 or text[pos - 1] != "\n":
            raise ValueError(f"marker {marker!r} not found in rendered prompt")
        ends.append(pos - 1)
        start = pos + len(marker)
    return Rendered(text, ends[0], ends[1])


def truncate_generation(generation: str, hit_limit: bool) -> tuple[str, str]:
    """Cut at the first verdict marker (dropping it and anything after); report why generation stopped."""
    pos = generation.find(MARKER)
    if pos >= 0:
        return generation[:pos].rstrip(), "final_verdict"
    return generation.rstrip(), "limit" if hit_limit else "eos"


def readout_text(prompt_text: str, generation: str, hit_limit: bool = False) -> tuple[str, str]:
    """Prompt + truncated reasoning + stub: the sequence whose next token is read out."""
    truncated, reason = truncate_generation(generation, hit_limit)
    return prompt_text + truncated + STUB, reason


def parse_written_verdict(generation: str, labels: tuple[str, str]) -> str | None:
    """The label word right after the first 'Final verdict: Response', else None."""
    key = f"{MARKER}: Response"
    pos = generation.find(key)
    if pos < 0:
        return None
    words = generation[pos + len(key):].split()
    if not words:
        return None
    word = words[0].strip(".,;:*_\"'()[]")
    return word if word in labels else None
