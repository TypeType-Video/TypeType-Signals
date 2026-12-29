"""The titles of one answer, read once: its steps ask for the same ones thirty times."""

import numpy as np

from .embeddings import Embedder


class Titles:
    """An embedder that has these titles at hand and asks the real one for the others."""

    def __init__(self, titles: list[str], embedder: Embedder):
        self._embedder = embedder
        self.name = getattr(embedder, "name", "")
        titles = list(dict.fromkeys(titles))
        there = self._asked(titles)
        self._rows = {title: -1 for title in titles}
        found = [title for title, known in zip(titles, there, strict=True) if known]
        self._rows |= {title: row for row, title in enumerate(found)}
        self._vectors = embedder.embed(found)
        if len(found) < len(titles):
            embedder.prefetch([title for title, row in self._rows.items() if row < 0])

    def _asked(self, titles: list[str]) -> list[bool]:
        known = getattr(self._embedder, "known", None)
        return known(titles) if known else [True] * len(titles)

    def known(self, titles: list[str]) -> list[bool]:
        if all(title in self._rows for title in titles):
            return [self._rows[title] >= 0 for title in titles]
        return self._asked(titles)

    def embed(self, titles: list[str]) -> np.ndarray:
        rows = [self._rows.get(title, -1) for title in titles]
        if -1 in rows:
            return self._embedder.embed(titles)
        return self._vectors[rows]

    def prefetch(self, titles: list[str]) -> None:
        if others := [title for title in titles if title not in self._rows]:
            self._embedder.prefetch(others)
