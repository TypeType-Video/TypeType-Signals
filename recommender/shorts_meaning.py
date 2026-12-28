"""How close the candidates are, by the meaning of their titles, to what was liked or skipped,
to what the person has been shown, and to each other."""

import numpy as np

from .contract_shorts import ShortsRequest
from .embeddings import Embedder
from .shorts_taste import Taste, title_text, weights_of

# Two titles this close (cosine) begin to speak of the same thing, and surely do at SAME: nine
# pairs in ten from different subjects are under 0.42, half of those of one subject over 0.46.
CLOSE = 0.42
SAME = 0.67
# A viewing speaks for titles a little further than CLOSE: 1 to 1.7 points of AUC better on what
# gets watched or skipped (2026-12-28). Starting lower brought nothing more.
HEARD = 0.35
HEARD_SKIPPED = 0.4
HEARD_WELL = 0.6
ALIKE = 0.55
# The Shorts before these may be tried again.
REMEMBERED = 100
# Newness of a title that has no vector yet.
UNREAD = 0.5
# Each subject is tried once before any is tried again. A Short of no known subject teaches less.
TRIED = 0.35
NO_SUBJECT = 0.6
# A subject is tried with a Short that is typical of it, so that the answer says something.
LEAST_TYPICAL = 0.3


class Meaning:
    def __init__(self, request: ShortsRequest, taste: Taste, embedder: Embedder):
        titles = [title_text(short.title) for short in request.candidates]
        self._count = len(titles)
        # Subjects by number, 0 for none: comparing names one by one took a fifth of an answer.
        self._numbers = {"": 0}
        self._subjects = [short.subject for short in request.candidates]
        self._numbered = np.array([self._number(subject) for subject in self._subjects], dtype=int)
        self._untried = np.where(self._numbered == 0, NO_SUBJECT, 1.0)
        self._tried = np.ones(self._count)
        for watch in (*request.watches[-REMEMBERED:], *request.recent):
            self._try(watch.subject)
        self._titles = taste.titles
        self.liking = np.zeros(self._count)
        self._new = np.full(self._count, UNREAD)
        self._nearest = np.full(self._count, -1)
        given = ready(titles, embedder)
        self._given = np.array(given, dtype=int)
        self._place = {index: row for row, index in enumerate(given)}
        self._vectors = embedder.embed([titles[i] for i in given])
        if given:
            self._new[self._given] = 1.0
            self._untried *= self._typical(embedder)
            self._around = _near(self._vectors @ self._vectors.T)
            self._compare(taste, embedder)
        recent = [title_text(short.title) for short in request.recent]
        there = ready(recent, embedder) if given else []
        shown: list[np.ndarray | None] = [None] * len(recent)
        if there:
            likeness = self._vectors @ embedder.embed([recent[i] for i in there]).T
            for i, column in zip(there, likeness.T, strict=True):
                shown[i] = column
        # For each Short given, the candidates that are like it, by their title or their subject.
        self._like: list[np.ndarray] = []
        for column, short in zip(shown, request.recent, strict=True):
            self._give(column, short.subject)

    def _number(self, subject: str) -> int:
        return self._numbers.setdefault(subject, len(self._numbers))

    def _typical(self, embedder: Embedder) -> np.ndarray:
        names = [name for name in dict.fromkeys(self._subjects) if name]
        result = np.ones(self._count)
        known = [names[i] for i in ready(names, embedder)]
        if not known:
            return result
        likeness = _near(self._vectors @ embedder.embed(known).T)
        column = {name: i for i, name in enumerate(known)}
        for index, row in self._place.items():
            if (i := column.get(self._subjects[index])) is not None:
                result[index] = LEAST_TYPICAL + (1 - LEAST_TYPICAL) * likeness[row, i]
        return result

    def _compare(self, taste: Taste, embedder: Embedder) -> None:
        told = ready(taste.titles, embedder)
        if not told:
            return
        weights = weights_of(taste)[told]
        vectors = embedder.embed([taste.titles[i] for i in told])
        likeness = self._vectors @ vectors.T
        start = np.where(weights > 0, HEARD, HEARD_SKIPPED).astype(np.float32)
        close = np.clip((likeness - start) / (HEARD_WELL - start), 0, 1)
        pull = close * weights
        self.liking[self._given] = np.tanh(pull.sum(axis=1))
        strongest = pull.argmax(axis=1)
        self._nearest[self._given] = np.where(pull.max(axis=1) > 0, np.array(told)[strongest], -1)
        # Newest first, the finished videos after the Shorts.
        shown = sum(i < min(REMEMBERED, taste.learned) for i in told)
        if shown:
            self._seen(likeness[:, :shown].max(axis=1))

    def _seen(self, likeness: np.ndarray | None) -> None:
        if likeness is not None and self._place:
            self._new[self._given] = np.minimum(self._new[self._given], 1 - _near(likeness))

    def newness(self) -> np.ndarray:
        """What is worth trying: never shown, and like many others never shown. Someone finds what
        they like sooner through the subjects there is much of than through oddities."""
        if not self._place:
            return self._new * self._untried * self._tried
        many = self._around @ self._new[self._given]
        result = self._new.copy()
        result[self._given] *= many / max(float(many.max()), 1e-6)
        return result * self._untried * self._tried

    def _try(self, subject: str) -> None:
        if subject:
            self._tried[self._numbered == self._number(subject)] = TRIED

    def nearest_title(self, index: int) -> str:
        """The liked title that says most for this candidate."""
        nearest = self._nearest[index]
        return self._titles[nearest] if nearest >= 0 else ""

    def show(self, index: int) -> None:
        """This candidate is given: what is like it is less new."""
        self._try(self._subjects[index])
        row = self._place.get(index)
        likeness = self._vectors @ self._vectors[row] if row is not None else None
        self._give(likeness, self._subjects[index])

    def _give(self, likeness: np.ndarray | None, subject: str) -> None:
        self._seen(likeness)
        like = (self._numbered == self._number(subject)) & (self._numbered > 0)
        if likeness is not None:
            like[self._given] |= likeness > ALIKE
        self._like.append(like)

    def alike(self, last: int) -> np.ndarray:
        """How many of the last Shorts given each candidate is like."""
        return sum(self._like[-last:], np.zeros(self._count))


def _near(likeness: np.ndarray) -> np.ndarray:
    return np.clip((likeness - CLOSE) / (SAME - CLOSE), 0, 1)


def ready(titles: list[str], embedder: Embedder) -> list[int]:
    """The titles that have a vector; the others are given one in the background."""
    known = getattr(embedder, "known", None)
    if known is None:
        return list(range(len(titles)))
    ready = known(titles)
    if missing := [t for t, there in zip(titles, ready, strict=True) if not there]:
        embedder.prefetch(missing)
    return [i for i, there in enumerate(ready) if there]
