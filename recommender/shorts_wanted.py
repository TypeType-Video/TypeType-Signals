"""What Server should have at hand for the next request: subjects to look for, and channels.

A search for "home" or "easy", two words of a bread recipe someone liked, brings back anything
at all. A word is asked for when its own meaning is close to the titles that carry it: 0.68 for
"curry" and "woodworking", 0.46 for "home", 0.37 for "best" (2026-12-27). Creators also stack
hashtags that have nothing to do with their Short: one that other Shorts carry too goes first.

Two words often say what one does not: "farming" is far from a Short called "Aura farming" (0.39)
and brings back tractors, when the two together are what it is about.
"""

import random
from collections import Counter, defaultdict

from .contract_shorts import Short
from .embeddings import Embedder
from .shorts_meaning import ready
from .shorts_taste import Taste, liked, neighbours, title_words

WANTED = 0.35
TELLING = 0.5
MAX_SUBJECTS = 8
MAX_CHANNELS = 24
# One Short liked lately is enough for a channel to come back.
WANTED_CHANNEL = 0.08
CONSIDERED = 24
TITLES = 6
# Creators' own hashtags are what Shorts are found by; subjects have already brought some.
TAG_BONUS = 0.2
SUBJECT_BONUS = 0.25
SHARED_BONUS = 0.25
ALONE_MOST = 2
# How much closer to the titles two words must be to be asked for in place of one.
CLEARER = 0.1
TELLING_TOGETHER = 0.6


def wanted_subjects(taste: Taste, offered: list[Short], embedder: Embedder) -> list[str]:
    shared = Counter(word for short in offered for word in title_words(short.title))
    scores: dict[str, float] = defaultdict(float)
    for source, bonus in (
        (taste.subjects, SUBJECT_BONUS),
        (taste.tags, TAG_BONUS),
        (taste.words, 0),
    ):
        for name, weight in source.items():
            if len(name) >= 4 and weight >= WANTED:
                scores[name] = max(
                    scores[name], liked(weight) + bonus + SHARED_BONUS * (shared[name] > 1)
                )
    best = sorted(scores, key=lambda name: (-scores[name], name))[:CONSIDERED]
    kept: dict[str, str] = {}
    for name in best:
        asked = name if name in taste.subjects else _telling(name, taste, embedder)
        # "farm aura" after "aura farming" would be the same search again.
        if asked and not (asked != name and _overlap(asked, kept)):
            kept.setdefault(asked, name)
    alone = [a for a, name in kept.items() if shared[name] <= 1 and name not in taste.subjects]
    left_out = set(alone[ALONE_MOST:])
    return [asked for asked in kept if asked not in left_out][:MAX_SUBJECTS]


def _overlap(pair: str, kept: dict[str, str]) -> bool:
    return any(set(pair.split()) & set(asked.split()) for asked in kept)


def _telling(name: str, taste: Taste, embedder: Embedder) -> str:
    """What to look for because of this word: itself, the word with its neighbour, or nothing."""
    carrying = [
        title
        for title, weight in zip(taste.titles, taste.weights, strict=True)
        if weight > 0 and name in title_words(title)
    ][:TITLES]
    pairs = list(dict.fromkeys(pair for title in carrying for pair in neighbours(title, name)))
    if not ready([name], embedder) or not ready(carrying, embedder):
        # Without a vector, a hashtag says enough of itself, and a word when it comes back.
        return name if name in taste.tags or len(carrying) > 1 else ""
    names = [name, *(pairs[i] for i in ready(pairs, embedder))]
    vectors = embedder.embed([*names, *carrying])
    close = (vectors[: len(names)] @ vectors[len(names) :].T).mean(axis=1)
    best = int(close.argmax())
    if close[best] < max(close[0] + CLEARER, TELLING_TOGETHER):
        best = 0
    return names[best] if close[best] >= TELLING else ""


def wanted_channels(taste: Taste, seed: int) -> list[str]:
    """Another draw at each request, the most liked coming out more often: always asking for the
    few best ones wears them out."""
    luck = random.Random(seed)
    liked_ones = {c: w for c, w in taste.channels.items() if w >= WANTED_CHANNEL and "/" in c}
    drawn = {c: luck.expovariate(w) for c, w in liked_ones.items()}
    return sorted(drawn, key=drawn.__getitem__)[:MAX_CHANNELS]
