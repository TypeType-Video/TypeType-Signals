"""The interests behind what someone liked lately, each under a name worth looking for.

Titles close in meaning are one interest, whatever their words, the widest first. Its name is the
word, or the two neighbours in a title, closest to what those titles share: "farming" is far from
a Short called "Aura farming", brings back tractors, and gives way to "aura farming".
"""

import math
from collections import Counter
from functools import lru_cache

import numpy as np

from .embeddings import Embedder
from .shorts_enough import LIKED, SAME_ABOVE, SKIPPED, usual
from .shorts_meaning import ready
from .shorts_taste import Viewing, neighbours, title_words

TOGETHER = 0.3
SHORTEST = 3
TELLING = 7
# What a name gains each time twice as many titles carry it, and loses if they are all elsewhere.
CARRIED = 0.06
ELSEWHERE = 0.3


def interests(viewings: list[Viewing], embedder: Embedder, most: int) -> list[str]:
    rows = ready([viewing.title for viewing in viewings], embedder)
    if not rows:
        return []
    titles = [viewings[i].title for i in rows]
    vectors = embedder.embed(titles)
    gains = np.array([viewings[i].gain for i in rows])
    weights = np.where((gains >= LIKED) | (gains <= SKIPPED), gains, 0)
    near = _near(vectors)
    carried = Counter(
        name
        for title, weight in zip(titles, weights, strict=True)
        if weight > 0
        for name in _names(title)
    )
    left = weights > 0
    found: dict[str, None] = {}
    while len(found) < most:
        wide = np.where(left, near @ np.where(left | (weights < 0), weights, 0), 0)
        middle = int(wide.argmax())
        if wide[middle] < LIKED:
            break
        group = np.flatnonzero(left & (near[middle] > TOGETHER))
        left[group] = False
        shared = weights[group] @ vectors[group]
        if name := _name([titles[i] for i in group], shared, carried, embedder):
            found.setdefault(name)
    return list(found)


def _near(vectors: np.ndarray) -> np.ndarray:
    likeness = vectors @ vectors.T
    others = likeness[~np.eye(len(vectors), dtype=bool)]
    near = np.clip((likeness - usual(others)) / SAME_ABOVE, 0, 1) if len(others) else likeness
    np.fill_diagonal(near, 1)
    return near


@lru_cache(maxsize=8_000)
def _names(title: str) -> frozenset[str]:
    alone = [word for word in title_words(title) if len(word) >= SHORTEST]
    return frozenset([*alone, *(pair for word in alone for pair in neighbours(title, word))])


def _name(titles: list[str], shared: np.ndarray, carried: Counter, embedder: Embedder) -> str:
    """Empty while the names have no vector yet: they are given one for a later request."""
    here = Counter(name for title in titles for name in _names(title))
    names = [name for name in here if here[name] > 1] or list(here)
    words = _told([name for name in names if " " not in name], shared, here, carried, embedder)
    best = set(sorted(words, key=lambda name: (-words[name], name))[:TELLING])
    pairs = [name for name in names if " " in name and best & set(name.split())]
    told = words | _told(pairs, shared, here, carried, embedder)
    return min(told, key=lambda name: (-told[name], name), default="")


def _told(
    names: list[str], shared: np.ndarray, here: Counter, carried: Counter, embedder: Embedder
) -> dict[str, float]:
    known = [names[i] for i in ready(names, embedder)]
    if not known:
        return {}
    likeness = embedder.embed(known) @ (shared / max(float(np.linalg.norm(shared)), 1e-6))
    return {
        name: float(close)
        + CARRIED * math.log2(here[name])
        - ELSEWHERE * (1 - here[name] / max(carried[name], here[name]))
        for name, close in zip(known, likeness, strict=True)
    }
