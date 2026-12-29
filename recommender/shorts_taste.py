"""What someone's last Shorts say they like, worked out again at every request.

A viewing is judged against what the same person usually plays of Shorts that long: playing 15
seconds whole says less than playing a minute whole. It counts twice, once fading with the
Shorts seen since, so an evening's subject goes away after two or three skips, and once fading
with the days.
"""

import math
import re
from collections import defaultdict
from dataclasses import dataclass, field
from functools import lru_cache
from itertools import pairwise

import numpy as np

from .contract_shorts import FinishedVideo, ShortsRequest, ShortWatch
from .labels import words
from .shorts_language import language_of

DAY_MS = 86_400_000
GLANCE_S = 2.0
REFUSED = -2.0
# A skip is rarer than a whole viewing, and says more.
SKIPPED_COUNTS = 2.0
# A Short later, a viewing counts 10 % less in the visit.
VISIT_FADE = 0.9
VISIT_WEIGHT = 0.9
# A month foretold viewings a little better than a week, and three months no better (2026-12-28).
HALF_LIFE_DAYS = 30
LASTING_WEIGHT = 0.15
# Skipping a Short of a subject takes a fifth from all that was liked of it before, and refusing it
# four fifths; liking one again does the same the other way. Without this, two hundred Shorts liked
# would take dozens of skips to forget.
CHANGE_OF_MIND = 0.4
# Finished videos say little of the Shorts someone may like, since both tastes differ: together
# they weigh as much as two Shorts liked, and less with each Short seen.
FINISHED_GAIN = 0.15
FINISHED_TOTAL = 1.5
FINISHED_FADE = 0.85
INTEREST_GAIN = 0.8
# What comes back from a channel liked weeks ago is watched to the end more often than the rest.
BEFORE_GAIN = 0.6
HIDDEN_GAIN = -2.0
# The share of a Short people play before any is known, up to 15 s, 30 s, a minute, longer.
USUAL_SHARE = (0.95, 0.75, 0.55, 0.35)
USUAL_PRIOR = 6
LENGTHS_S = (15, 30, 60)
LAST = 8

# Hashtags and words Shorts carry whatever they show.
COMMON = frozenset(
    """short shorts youtubeshorts ytshorts shortsfeed shortvideo shortsvideo shortsviral viral
    viralvideo viralshorts viralreels fyp foryou foryoupage trending trend trendingshorts reels
    reel tiktok youtube video videos subscribe explore part wait end pov day new ever funny
    satisfying amazing omg wow love life like minute 1minute oneminute 1million million""".split()  # noqa: SIM905
)
_HASHTAG = re.compile(r"#(\w+)")
_MARKS = re.compile(r"[#_|]+")
_SAID = re.compile(r"[^\W_]+")
_TAGGED = re.compile(r"[#@]\S+")
# So many liked titles of a known language before the others are put behind.
LANGUAGES_KNOWN = 4


@dataclass
class Viewing:
    """One of the last Shorts, and how it was received."""

    title: str
    channel_url: str
    subject: str
    gain: float
    at: int
    key: int = 0


@dataclass
class Taste:
    """Titles with what each weighs, and the weight of words, channels and subjects."""

    titles: list[str] = field(default_factory=list)
    weights: list[float] = field(default_factory=list)
    words: dict[str, float] = field(default_factory=lambda: defaultdict(float))
    tags: dict[str, float] = field(default_factory=lambda: defaultdict(float))
    channels: dict[str, float] = field(default_factory=lambda: defaultdict(float))
    subjects: dict[str, float] = field(default_factory=lambda: defaultdict(float))
    # How many liked titles are in each language.
    languages: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    # Newest first.
    viewings: list[Viewing] = field(default_factory=list)
    learned: int = 0
    # How the last Shorts were received, from 0 (all skipped) to 1.
    received: float = 0

    def add(self, watch: ShortWatch | FinishedVideo, weight: float) -> None:
        if watch.title:
            self.titles.append(title_text(watch.title))
            self.weights.append(weight)
            if weight > 0 and (language := language_of(watch.title)):
                self.languages[language] += 1
        # A title full of words, or of hashtags, says less with each of them.
        for names, total in (
            (title_words(watch.title), self.words),
            (hashtags(watch.title), self.tags),
        ):
            for name in names:
                total[name] += weight / math.sqrt(max(1, len(names) / 3))
        if watch.channel_url:
            self.channels[watch.channel_url] += weight
        if subject := getattr(watch, "subject", ""):
            self.subjects[subject] += weight

    def foreign(self, title: str) -> bool:
        """A title in a language the person never liked anything in, once theirs are known."""
        if sum(self.languages.values()) < LANGUAGES_KNOWN:
            return False
        language = language_of(title)
        return bool(language) and language not in self.languages


# The same Shorts are offered again and again, to everyone: reading their titles once halves the
# time of an answer.
@lru_cache(maxsize=50_000)
def title_words(title: str) -> tuple[str, ...]:
    return tuple(word for word in words(title) if word not in COMMON)


@lru_cache(maxsize=50_000)
def title_text(title: str) -> str:
    """What the model reads. The hashtags stay, as words: many Shorts have nothing else for a
    title, and without them two Shorts about the guitar were no closer than any other two (0.57,
    0.5 being chance; 1.00 with them, on 1,298 titles, 2026-12-27)."""
    kept = (word for word in _MARKS.sub(" ", title).split() if word.lower() not in COMMON)
    return " ".join(kept) or title


def neighbours(title: str, name: str) -> list[str]:
    """This word of a title with the one before it, and with the one after it."""
    said = title_words(title)
    order = [word for word in _SAID.findall(title.lower()) if word in said]
    pairs = [f"{a} {b}" for a, b in pairwise(order) if name in (a, b) and a != b]
    return list(dict.fromkeys(pairs))


@lru_cache(maxsize=50_000)
def hashtags(title: str) -> tuple[str, ...]:
    tags = dict.fromkeys(tag.lower() for tag in _HASHTAG.findall(title))
    return tuple(t for t in tags if t not in COMMON and len(t) >= 3 and not t.isdigit())


@lru_cache(maxsize=50_000)
def nameless(title: str) -> bool:
    """Nothing but hashtags, or nothing at all."""
    return not any(letter.isalpha() for letter in _TAGGED.sub(" ", title))


def liked(weight: float) -> float:
    """A sum of viewings as a taste, from -1 to 1."""
    return math.tanh(weight)


class Usual:
    """The share of a Short this person plays, per length."""

    def __init__(self):
        self._sums = [share * USUAL_PRIOR for share in USUAL_SHARE]
        self._counts = [USUAL_PRIOR] * len(USUAL_SHARE)

    def gain(self, watch: ShortWatch) -> float:
        """What a viewing tells, from -0.5 to 1, or a refusal."""
        if watch.refused:
            return REFUSED
        if watch.watched_s <= 0 or watch.duration_s <= 0:
            return 0
        share = min(watch.watched_s / watch.duration_s, 2)
        if watch.watched_s < GLANCE_S and share < 0.5:
            return -0.5
        length = sum(watch.duration_s > limit for limit in LENGTHS_S)
        usual = self._sums[length] / self._counts[length]
        if watch.watched_s >= GLANCE_S:
            self._sums[length] += min(share, 1)
            self._counts[length] += 1
        if share >= usual:
            return min(1, 0.3 + 0.7 * (share - usual) / max(0.25, 1 - usual / 2))
        return max(-0.4, 0.3 - 0.7 * (usual - share) / usual)


def taste_of(request: ShortsRequest) -> Taste:
    usual = Usual()
    told = [(watch, gain) for watch in request.watches if (gain := usual.gain(watch))]
    last = [min(max(gain, 0), 1) for _, gain in told[-LAST:]]
    taste = Taste(learned=len(told), received=sum(last) / len(last) if last else 0)
    changed: dict[tuple[str, bool], float] = defaultdict(lambda: 1.0)
    for since, (watch, gain) in enumerate(reversed(told)):
        days = max(0, request.now - watch.at) / DAY_MS
        fade = VISIT_WEIGHT * VISIT_FADE**since + LASTING_WEIGHT * 0.5 ** (days / HALF_LIFE_DAYS)
        if watch.subject:
            fade *= changed[watch.subject, gain > 0]
            changed[watch.subject, gain < 0] *= max(0, 1 - CHANGE_OF_MIND * abs(gain))
        taste.add(watch, gain * fade * (SKIPPED_COUNTS if gain < 0 else 1))
        if watch.title:
            taste.viewings.append(
                Viewing(
                    title_text(watch.title),
                    watch.channel_url,
                    watch.subject,
                    gain,
                    watch.at,
                    watch.key,
                )
            )
    if request.finished:
        weight = min(FINISHED_GAIN, FINISHED_TOTAL / len(request.finished))
        for video in request.finished:
            taste.add(video, weight * FINISHED_FADE ** len(told))
    for channel in request.channels:
        taste.channels[channel] += BEFORE_GAIN
    for interest in request.interests:
        taste.add(FinishedVideo(title=interest), INTEREST_GAIN)
        taste.subjects[interest.lower()] += INTEREST_GAIN
    for title in request.hidden:
        taste.add(FinishedVideo(title=title), HIDDEN_GAIN)
    return taste


def weights_of(taste: Taste) -> np.ndarray:
    return np.array(taste.weights, dtype=np.float32)
