"""What Server should have at hand for the next request: subjects to look for, and channels."""

import random

from .embeddings import Embedder
from .shorts_interests import interests
from .shorts_taste import Taste

WANTED = 0.35
MAX_SUBJECTS = 8
# The subjects already looked for that were liked, and the interests of the evening, leave room for
# those of the last weeks.
KNOWN_MOST = 3
LATELY = 40
LATELY_MOST = 2
GUESSED = 2
MAX_CHANNELS = 24
# One Short liked lately is enough for a channel to come back.
WANTED_CHANNEL = 0.08


def wanted_subjects(taste: Taste, embedder: Embedder) -> list[str]:
    told = interests(taste.viewings[:LATELY], embedder, LATELY_MOST)
    told += interests(taste.viewings, embedder, MAX_SUBJECTS)
    # Without vectors, a hashtag says more of itself than a word.
    guessed = [*_best(taste.tags), *_best(taste.words)][:GUESSED]
    kept: list[str] = []
    for name in [*_best(taste.subjects)[:KNOWN_MOST], *(told or guessed)]:
        # "farm aura" after "aura farm" would be the same search again.
        if not any(set(name.split()) & set(other.split()) for other in kept):
            kept.append(name)
    return kept[:MAX_SUBJECTS]


def _best(names: dict[str, float]) -> list[str]:
    liked = [name for name, weight in names.items() if weight >= WANTED and len(name) >= 4]
    return sorted(liked, key=lambda name: (-names[name], name))


def wanted_channels(taste: Taste, before: list[str], seed: int) -> list[str]:
    """Another draw at each request, the most liked coming out more often: always asking for the
    few best ones wears them out. Half of them were liked before the last viewings."""
    luck = random.Random(seed)
    liked_ones = {c: w for c, w in taste.channels.items() if w >= WANTED_CHANNEL and "/" in c}
    drawn = {c: luck.expovariate(w) for c, w in liked_ones.items() if c not in before}
    room = max(MAX_CHANNELS // 2, MAX_CHANNELS - len(drawn))
    old = luck.sample(before, min(len(before), room))
    return [*sorted(drawn, key=drawn.__getitem__)[: MAX_CHANNELS - len(old)], *old]
