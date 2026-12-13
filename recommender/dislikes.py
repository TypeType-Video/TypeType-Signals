"""What a dislike changes: the video is forgotten, its creator and its subject count less.

A disliked video is never shown, and having watched it, even to the end, says nothing about
what the person wants more of: it starts no recommendation. Other videos only go down, they
are not removed: someone can dislike one video of a creator or a subject they enjoy. To see
none of them, the person mutes the creator or the subject.
"""

from collections import Counter

import numpy as np

from .contract import Snapshot, VideoRef
from .embeddings import Embedder
from .labels import informative, topic_text

# What a dislike takes from a score, at its strongest. Close to the weight of a video just
# watched: a creator disliked three times ends below the others, whatever brought the video.
DISLIKE_WEIGHT = 0.6
# Dislikes of a creator, likes taken off, that count in full; one counts for a third.
FULL_DISLIKES = 3
# A title this close to a disliked one is about the same subject (as in the interest groups).
SAME_SUBJECT = 0.55
# The most a subject counts, against 1 for a creator: one disliked video says little about
# every video of its subject. With the weights above, it takes back what `topic` adds.
SUBJECT_SHARE = 1 / 3
# Titles compared with the candidates, the newest dislikes first, and those never read before
# embedded for this page; the others are read in the background, for the next one.
MAX_TITLES = 100
TITLES_NOW = 20


def forgotten(snapshot: Snapshot) -> set[str]:
    """The videos whose watches and likes teach nothing."""
    return {item.video_url for item in snapshot.dislikes}


class Dislikes:
    """How much the dislikes of one person weigh on a candidate, from 0 to 1."""

    def __init__(self, snapshot: Snapshot):
        self._creators: Counter[str] = Counter(
            item.channel_url for item in snapshot.dislikes if item.channel_url
        )
        if self._creators:
            for like in snapshot.favorites:
                if like.channel_url in self._creators:
                    self._creators[like.channel_url] -= 1
        self._titles = _titles(snapshot.dislikes)

    @property
    def has_subjects(self) -> bool:
        return bool(self._titles)

    def creator(self, channel_url: str) -> float:
        return min(max(self._creators[channel_url], 0), FULL_DISLIKES) / FULL_DISLIKES

    def subjects(self, vectors: np.ndarray, embedder: Embedder) -> np.ndarray:
        """For each candidate, how close its title is to the closest disliked one."""
        titles = _read_now(self._titles, embedder)
        if not titles or not len(vectors):
            return np.zeros(len(vectors))
        closeness = (vectors @ embedder.embed(titles).T).max(axis=1)
        return np.where(closeness >= SAME_SUBJECT, SUBJECT_SHARE * closeness, 0.0)


def _titles(dislikes: list[VideoRef]) -> list[str]:
    newest = sorted(dislikes, key=lambda item: -(item.added_at or 0))
    texts = [topic_text(item.title) for item in newest if informative(item.title)]
    return list(dict.fromkeys(texts))[:MAX_TITLES]


def _read_now(titles: list[str], embedder: Embedder) -> list[str]:
    known = getattr(embedder, "known", None)
    if known is None or not titles:
        return titles
    ready = known(titles)
    cold = [title for title, is_ready in zip(titles, ready, strict=True) if not is_ready]
    later = set(cold[TITLES_NOW:])
    if later:
        embedder.prefetch(cold[TITLES_NOW:])
    return [title for title in titles if title not in later]
