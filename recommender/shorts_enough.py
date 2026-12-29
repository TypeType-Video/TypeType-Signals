"""When someone has had enough of a subject, whatever they thought of it before.

What is liked for good must fall silent the moment it no longer is: without this, someone tired of
what they had liked for weeks was still given 12 of it in 20 Shorts, instead of 2. People go on
liking what they skip once, so one skip among others means little. Skips that follow each other on
Shorts alike mean the subject is over for now, and one refusal means it at once.
"""

import numpy as np

from .contract_shorts import Short
from .embeddings import Embedder
from .shorts_meaning import ready
from .shorts_taste import Viewing, title_text

LAST = 150
# Title models do not agree on what a likeness of 0.4 means, so "alike" is measured from what is
# usual between these Shorts and these viewings.
SPREADS = 0.4
SAME_ABOVE = 0.25
SKIPPED = -0.3
LIKED = 0.3
REFUSED = -1.0
# In skips: a refusal, what is forgiven, and what is enough. One liked in between takes one back.
REFUSAL = 6.0
FORGIVEN = 1.0
ENOUGH = 3.0


def had_enough(shorts: list[Short], viewings: list[Viewing], embedder: Embedder) -> np.ndarray:
    """From 0 to 1 for each Short, given the viewings, newest first."""
    viewings = viewings[:LAST]
    if not viewings:
        return np.zeros(len(shorts))
    near = _near(shorts, viewings, embedder)
    numbers = {"": 0}
    subjects, seen = (
        np.array([numbers.setdefault(one.subject, len(numbers)) for one in some])
        for some in (shorts, viewings)
    )
    near[(subjects[:, None] == seen[None]) & (subjects[:, None] > 0)] = 1
    return _over(near, np.array([viewing.gain for viewing in viewings]))


def _near(shorts: list[Short], viewings: list[Viewing], embedder: Embedder) -> np.ndarray:
    """How much each Short is like each viewing, from 0 to 1; 0 without a vector."""
    result = np.zeros((len(shorts), len(viewings)))
    titles = [title_text(short.title) for short in shorts]
    rows = ready(titles, embedder)
    columns = ready([viewing.title for viewing in viewings], embedder)
    if rows and columns:
        read = embedder.embed([titles[i] for i in rows])
        likeness = read @ embedder.embed([viewings[i].title for i in columns]).T
        above = (likeness - usual(likeness)) / SAME_ABOVE
        result[np.ix_(rows, columns)] = np.clip(above, 0, 1)
    return result


def usual(likeness: np.ndarray) -> float:
    # Sorting takes a quarter of the time of np.percentile, for the same numbers.
    order = np.sort(likeness, axis=None)
    place = np.array((0.25, 0.5, 0.75)) * (len(order) - 1)
    under = place.astype(int)
    above = np.minimum(under + 1, len(order) - 1)
    low, middle, high = order[under] + (order[above] - order[under]) * (place - under)
    return float(middle + SPREADS * (high - low))


def _over(near: np.ndarray, gains: np.ndarray) -> np.ndarray:
    told = np.where(gains <= SKIPPED, 1.0, np.where(gains >= LIKED, -1.0, 0.0))
    told[gains <= REFUSED] = REFUSAL
    worst = np.cumsum(near * told, axis=1).max(axis=1)
    return np.clip((worst - FORGIVEN) / (ENOUGH - FORGIVEN), 0, 1)
