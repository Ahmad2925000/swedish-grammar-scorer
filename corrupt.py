"""Rule-based generator of synthetic grammatical errors for Swedish text.

Each operation takes a token list (words, punctuation and whitespace kept as
separate tokens so the text can be rebuilt exactly) and returns a short error
description, or None if the operation was not applicable.
"""
from __future__ import annotations

import random
import re
from typing import Callable

TOKEN_RE = re.compile(r"\w+|[^\w\s]|\s+", re.UNICODE)

# Function-word confusions that are typical errors in written Swedish.
# Some swaps can yield a valid sentence by chance, so labels are slightly noisy.
SWAPS = {
    "en": "ett", "ett": "en",
    "den": "det", "det": "den",
    "de": "dem", "dem": "de",
    "att": "och", "och": "att",
    "på": "av", "av": "på",
    "som": "vad", "är": "ä",
    "inte": "ickte", "mycket": "mycke",
}


def _is_word(tok: str) -> bool:
    return bool(re.match(r"\w", tok))


def _word_idx(tokens: list[str]) -> list[int]:
    return [i for i, t in enumerate(tokens) if _is_word(t)]


def _match_case(src: str, dst: str) -> str:
    return dst.capitalize() if src[:1].isupper() else dst


def delete_word(tokens, rng):
    idx = [i for i in _word_idx(tokens) if i > 0]
    if len(idx) < 4:
        return None
    i = rng.choice(idx)
    word = tokens[i]
    del tokens[i]
    if i < len(tokens) and tokens[i].isspace():
        del tokens[i]
    return f"deleted word '{word}'"


def swap_adjacent(tokens, rng):
    pairs = [i for i in _word_idx(tokens)
             if i + 2 < len(tokens) and tokens[i + 1] == " " and _is_word(tokens[i + 2])]
    if not pairs:
        return None
    i = rng.choice(pairs)
    a, b = tokens[i], tokens[i + 2]
    if a.lower() == b.lower():
        return None
    tokens[i], tokens[i + 2] = b, a
    return f"swapped '{a}' and '{b}'"


def duplicate_word(tokens, rng):
    idx = _word_idx(tokens)
    if not idx:
        return None
    i = rng.choice(idx)
    word = tokens[i]
    tokens[i + 1:i + 1] = [" ", word]
    return f"duplicated word '{word}'"


def swap_function_word(tokens, rng):
    cands = [i for i in _word_idx(tokens) if tokens[i].lower() in SWAPS]
    if not cands:
        return None
    i = rng.choice(cands)
    old = tokens[i]
    new = _match_case(old, SWAPS[old.lower()])
    tokens[i] = new
    return f"replaced '{old}' with '{new}'"


def split_compound(tokens, rng):
    """Särskrivning: a compound noun written as two words."""
    cands = [i for i in _word_idx(tokens) if len(tokens[i]) >= 8 and tokens[i].isalpha()]
    if not cands:
        return None
    i = rng.choice(cands)
    w = tokens[i]
    k = rng.randint(3, len(w) - 3)
    tokens[i] = w[:k] + " " + w[k:]
    return f"split compound '{w}'"


def typo(tokens, rng):
    cands = [i for i in _word_idx(tokens) if len(tokens[i]) >= 5 and tokens[i].isalpha()]
    if not cands:
        return None
    i = rng.choice(cands)
    w = tokens[i]
    k = rng.randint(1, len(w) - 2)
    if rng.random() < 0.5:
        new = w[:k] + w[k + 1] + w[k] + w[k + 2:]  # transposition
    else:
        new = w[:k] + w[k + 1:]  # dropped letter
    if new == w:
        return None
    tokens[i] = new
    return f"misspelled '{w}' as '{new}'"


def suffix_swap(tokens, rng):
    """Wrong definite ending, e.g. -en <-> -et."""
    cands = [i for i in _word_idx(tokens)
             if len(tokens[i]) >= 6 and tokens[i][-2:] in ("en", "et") and tokens[i].islower()]
    if not cands:
        return None
    i = rng.choice(cands)
    w = tokens[i]
    new = w[:-2] + ("et" if w.endswith("en") else "en")
    tokens[i] = new
    return f"wrong ending '{w}' -> '{new}'"


OPS: list[tuple[Callable, float]] = [
    (delete_word, 2.0), (swap_adjacent, 2.0), (duplicate_word, 1.0),
    (swap_function_word, 2.0), (split_compound, 1.5), (typo, 1.5), (suffix_swap, 1.0),
]


def corrupt(text: str, n_errors: int, rng: random.Random) -> tuple[str, list[str]]:
    """Apply up to `n_errors` random errors. Returns (new_text, descriptions)."""
    tokens = TOKEN_RE.findall(text)
    ops, weights = zip(*OPS)
    done: list[str] = []
    attempts = 0
    while len(done) < n_errors and attempts < 10 * n_errors:
        attempts += 1
        op = rng.choices(ops, weights=weights)[0]
        desc = op(tokens, rng)
        if desc:
            done.append(desc)
    return "".join(tokens), done


def score_for(n_errors: int, good_score: float = 0.95) -> float:
    """Target score on the same scale as the organisers' starter data:
    clean ~0.95, one error ~0.4, each extra error lowers it further (floor 0.05)."""
    if n_errors == 0:
        return good_score
    return round(max(0.05, 0.5 - 0.12 * n_errors), 2)
