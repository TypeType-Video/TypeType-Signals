"""Chooses the next Shorts: mostly what the person likes, some from elsewhere.

A candidate is close to what was liked in four ways: the meaning of its title, its words, its
channel, and the subject it was found under. Meaning reads any language and joins a chair and a
dovetail; it is used only for titles that already have a vector, and the others get theirs in
the background for a later request, so nobody waits for the model while scrolling.
"""

import math
import random
from dataclasses import dataclass

import numpy as np

from .contract_shorts import PickedShort, Short, ShortReason, ShortsAnswer, ShortsRequest
from .embeddings import Embedder, foreground
from .pictures import Pictures
from .shorts_enough import had_enough
from .shorts_meaning import Meaning
from .shorts_memory import Memory
from .shorts_taste import Taste, liked, nameless, taste_of, title_text, title_words
from .shorts_titles import Titles
from .shorts_wanted import wanted_channels, wanted_subjects
from .shorts_words import senses

MEANING_WEIGHT = 1.0
WORDS_WEIGHT = 0.8
CHANNEL_WEIGHT = 0.6
SUBJECT_WEIGHT = 0.55
GAIN_WEIGHT = 0.3
FRESH_WEIGHT = 0.12
VIEWS_WEIGHT = 0.12
USUAL_RENOWN = 0.8
MEMORY_WEIGHT = 3.0
FOLLOWED_BONUS = 0.12
LUCK = 0.05
# Titles of hashtags alone: 1 in 77 of what YouTube gives, 1 in 11 of our shelves (2026-12-27). A
# thousand people like them hardly less, and refuse them 1.4 times as often.
NAMELESS_MALUS = 0.2
FOREIGN_MALUS = 0.5
# What the person was never shown is worth trying, all the more while the last ones are skipped.
NEW_WEIGHT = 0.8
WELL_RECEIVED = 0.35
# One Short in five comes from what nothing is known about yet, and one in two for someone new,
# whose taste is only guessed.
EXPLORE_EVERY = 5
EXPLORE_EVERY_NEW = 2
LEARNED_ENOUGH = 5
UNKNOWN = (-0.35, 0.12)
CHANNEL_GAP = 12
# YouTube brings a channel someone likes back after 4 Shorts, hardly ever sooner (4,763 Shorts of
# one account, 2026-12-27).
LIKED_GAP = 4
LIKED_CHANNEL = 0.35
WINDOW = 10
# How many of the best Shorts are worth seeing, and how many pictures one answer asks for.
LOOKED_AT = 40
PICTURES_MOST = 16
ALIKE_MOST = 6
FOLLOWED_MOST = 1
# In a window, so that the channels already liked leave room for others.
LIKED_MOST = 5


@dataclass
class Scored:
    short: Short
    score: float
    affinity: float
    reason: ShortReason


def next_shorts(
    request: ShortsRequest, embedder: Embedder, pictures: Pictures | None = None
) -> ShortsAnswer:
    with foreground():
        taste = taste_of(request)
        embedder = Titles(_titles(request, taste), embedder)
        meaning = Meaning(request, taste, embedder)
        memory = Memory(request.memory, embedder, pictures)
        kept = memory.learn(taste.viewings)
    pool = scored(request, taste, meaning, embedder, memory)
    picked = Arrangement(request, taste, meaning, pool).picked()
    return ShortsAnswer(
        videos=[PickedShort(url=s.short.url, reason=s.reason) for s in picked],
        subjects=wanted_subjects(taste, embedder),
        channels=wanted_channels(taste, request.channels, request.seed),
        memory=kept,
        pictures=_unseen(picked, pool, pictures),
    )


def _titles(request: ShortsRequest, taste: Taste) -> list[str]:
    shorts = (*request.candidates, *request.recent)
    return [*(title_text(short.title) for short in shorts), *taste.titles]


def _unseen(picked: list[Scored], pool: list[Scored], pictures: Pictures | None) -> list[str]:
    """The Shorts about to be played first, for what they will teach, then those that come next."""
    if pictures is None:
        return []
    best = sorted(pool, key=lambda scored: -scored.score)[:LOOKED_AT]
    order = {s.short.key: s.short.url for s in (*picked, *best) if s.short.key}
    known = pictures.vectors(list(order))
    return [url for key, url in order.items() if key not in known and not pictures.coming(key)][
        :PICTURES_MOST
    ]


def scored(
    request: ShortsRequest,
    taste: Taste,
    meaning: Meaning,
    embedder: Embedder,
    memory: Memory,
) -> list[Scored]:
    """Each candidate with what the person would think of it, in the order they came."""
    luck = random.Random(request.seed)
    parts = [title_words(short.title) for short in request.candidates]
    rarity = _rarity(parts)
    sense = senses(set(rarity), taste, embedder)
    lasting = MEMORY_WEIGHT * memory.foretells(request.candidates)
    enough = had_enough(request.candidates, taste.viewings, embedder)
    lasting -= enough * (lasting - min(lasting.min(initial=0), 0))
    told = {
        word: rare * liked(taste.words[word]) * sense.get(word, 1)
        for word, rare in rarity.items()
        if word in taste.words
    }
    pool = []
    for i, short in enumerate(request.candidates):
        by = {
            "taste": MEANING_WEIGHT * float(meaning.liking[i])
            + WORDS_WEIGHT * _words_liked(parts[i], rarity, told),
            "channel": CHANNEL_WEIGHT * liked(taste.channels.get(short.channel_url, 0)),
            "subject": SUBJECT_WEIGHT * liked(taste.subjects.get(short.subject, 0)),
        }
        affinity = sum(by.values())
        score = (
            affinity
            + float(lasting[i])
            + GAIN_WEIGHT * short.gain
            + FRESH_WEIGHT * _fresh(short, request.now)
            + VIEWS_WEIGHT * _renown(short.views)
            + FOLLOWED_BONUS * short.followed
            - NAMELESS_MALUS * nameless(short.title)
            - FOREIGN_MALUS * taste.foreign(short.title)
            - LUCK * math.log(-math.log(min(max(luck.random(), 1e-6), 1 - 1e-6)))
        )
        reason = _reason(short, by, affinity, meaning.nearest_title(i))
        pool.append(Scored(short, score, affinity, reason))
    return pool


def _reason(short: Short, by: dict[str, float], affinity: float, about: str) -> ShortReason:
    if short.followed:
        return ShortReason(kind="followed", about=short.channel_url)
    if affinity < UNKNOWN[1]:
        return ShortReason(kind="discovery", about=short.subject)
    kind = max(by, key=by.__getitem__)
    named = {"taste": about, "channel": short.channel_url, "subject": short.subject}
    return ShortReason(kind=kind, about=named[kind])


def _rarity(parts: list[tuple[str, ...]]) -> dict[str, float]:
    """A word few Shorts carry says more than one many carry."""
    counts: dict[str, int] = {}
    for some in parts:
        for word in some:
            counts[word] = counts.get(word, 0) + 1
    return {word: math.log(1 + len(parts) / n) for word, n in counts.items()}


def _words_liked(some: tuple[str, ...], rarity: dict[str, float], told: dict[str, float]) -> float:
    total = sum(rarity[word] for word in some)
    if not total:
        return 0
    return sum(told.get(word, 0) for word in some) / math.sqrt(total * max(total, 8))


def _fresh(short: Short, now: int) -> float:
    if short.uploaded <= 0:
        return 0
    return 1 / (1 + max(0, now - short.uploaded) / 86_400_000 / 7)


def _renown(views: int) -> float:
    """0 without views, 1 around ten millions; the feed YouTube shows anyone does not tell them."""
    if views < 0:
        return USUAL_RENOWN
    return min(1, math.log10(views) / 7) if views > 0 else 0


class Arrangement:
    """The order they are given in: the best first, channels and subjects kept apart, and room
    for what is new."""

    def __init__(self, request: ShortsRequest, taste: Taste, meaning: Meaning, pool: list[Scored]):
        self._limit = request.limit
        self._recent = list(request.recent)
        self._pool = pool
        self._meaning = meaning
        self._scores = np.array([s.score for s in pool])
        self._affinities = np.array([s.affinity for s in pool])
        self._liked = {c for c, weight in taste.channels.items() if weight >= LIKED_CHANNEL}
        self._familiar = {c for c, weight in taste.channels.items() if weight > 0}
        self._discovered = np.array(
            [s.short.channel_url not in self._familiar for s in pool], dtype=bool
        )
        self._every = EXPLORE_EVERY if taste.learned >= LEARNED_ENOUGH else EXPLORE_EVERY_NEW
        self._unsure = 1 - min(taste.received / WELL_RECEIVED, 1)
        self._free = np.ones(len(pool), dtype=bool)

    def picked(self) -> list[Scored]:
        picked = []
        while len(picked) < self._limit:
            place = len(self._recent)
            explore = place % self._every == self._every - 1
            index = self._choice(explore)
            if index is None:
                break
            self._free[index] = False
            self._meaning.show(index)
            picked.append(self._pool[index])
            self._recent.append(self._pool[index].short)
        return picked

    def _choice(self, explore: bool) -> int | None:
        """The best the rules allow at this place; without one, they give way in turn."""
        new = NEW_WEIGHT * (1.0 if explore else self._unsure) * self._meaning.newness()
        scores = self._scores + new
        unknown = (self._affinities > UNKNOWN[0]) & (self._affinities < UNKNOWN[1])
        alike = self._meaning.alike(WINDOW - 1) < ALIKE_MOST
        if sum(s.channel_url in self._familiar for s in self._recent[1 - WINDOW :]) >= LIKED_MOST:
            alike = alike & self._discovered
        for allowed in (alike & unknown, alike, None) if explore else (alike, None):
            gap = 2 if allowed is None else CHANNEL_GAP
            free = self._free if allowed is None else self._free & allowed
            index = self._first(np.where(free, scores, -np.inf), gap)
            if index is not None:
                return index
        return None

    def _first(self, scores: np.ndarray, gap: int) -> int | None:
        near = {s.channel_url for s in self._recent[-min(gap, LIKED_GAP) :]}
        channels = {s.channel_url for s in self._recent[-gap:]} - self._liked | near
        channels -= {""}
        titles = {s.title for s in self._recent[-40:]}
        full = sum(s.followed for s in self._recent[-WINDOW:]) >= FOLLOWED_MOST
        for index in np.argsort(-scores, kind="stable"):
            if scores[index] == -np.inf:
                return None
            short = self._pool[index].short
            if short.channel_url in channels or short.title in titles or short.followed and full:
                continue
            return int(index)
        return None
