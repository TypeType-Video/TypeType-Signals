"""What Server should have at hand for the next request: subjects to look for, and channels.

A search for "home" or "easy", two words of a bread recipe someone liked, brings back anything
at all. A word is asked for when its own meaning is close to the titles that carry it: 0.68 for
"curry" and "woodworking", 0.46 for "home", 0.37 for "best" (2026-12-27). Creators also stack
hashtags that have nothing to do with their Short: one that other Shorts carry too goes first.
"""

from collections import Counter, defaultdict

from .contract_shorts import Short
from .embeddings import Embedder
from .shorts_meaning import ready
from .shorts_taste import Taste, liked, title_words

WANTED = 0.35
TELLING = 0.5
MAX_SUBJECTS = 8
MAX_CHANNELS = 4
CONSIDERED = 24
TITLES = 6
# Creators' own hashtags are what Shorts are found by; subjects have already brought some.
TAG_BONUS = 0.2
SUBJECT_BONUS = 0.25
SHARED_BONUS = 0.25
ALONE_MOST = 2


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
    kept = [name for name in best if name in taste.subjects or _telling(name, taste, embedder)]
    alone = [name for name in kept if shared[name] <= 1 and name not in taste.subjects]
    left_out = set(alone[ALONE_MOST:])
    return [name for name in kept if name not in left_out][:MAX_SUBJECTS]


def _telling(name: str, taste: Taste, embedder: Embedder) -> bool:
    carrying = [
        title
        for title, weight in zip(taste.titles, taste.weights, strict=True)
        if weight > 0 and name in title_words(title)
    ][:TITLES]
    if not ready([name], embedder) or not ready(carrying, embedder):
        # Without a vector, a hashtag says enough of itself, and a word when it comes back.
        return name in taste.tags or len(carrying) > 1
    vectors = embedder.embed([name, *carrying])
    return float((vectors[1:] @ vectors[0]).mean()) >= TELLING


def wanted_channels(taste: Taste) -> list[str]:
    known = [c for c, weight in taste.channels.items() if weight >= WANTED and "/" in c]
    return sorted(known, key=lambda c: (-taste.channels[c], c))[:MAX_CHANNELS]
