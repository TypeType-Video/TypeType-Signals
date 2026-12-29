"""What someone likes in Shorts for good: a small model of their own, in five kilobytes.

The last 300 viewings are four days of someone who watches a lot. Here, one weight for each number
of the vectors of a title and of its pictures, and for each group of channels, foretell how a Short
will be received, and every viewing moves them a little toward what happened. Server keeps the
result and sends it back; no title can be read from it. Going through thousands of viewings again
at each request did no better.
"""

import struct
from base64 import b64decode, b64encode
from zlib import crc32

import numpy as np

from .contract_shorts import Short
from .embeddings import Embedder
from .pictures import Pictures
from .shorts_meaning import ready
from .shorts_taste import Viewing, title_text

STEP = 0.05
CHANNEL_GROUPS = 512
# What a channel says next to a title.
CHANNEL = 0.5
BIAS = 0.3
# It is written again once so many viewings are new and their titles read, or without the titles
# still to be read once so many wait.
WORTH_WRITING = 20
WAITED_ENOUGH = 100
_HEAD = struct.Struct("<Iq")


class Memory:
    def __init__(self, kept: str, embedder: Embedder, pictures: Pictures | None = None):
        self._embedder = embedder
        self._pictures = pictures
        seen_by = pictures.name if pictures else ""
        self._made_by = crc32(f"1/{getattr(embedder, 'name', '')}/{seen_by}".encode())
        # The last viewing learned.
        self._until = 0
        self._weights = np.zeros(0, dtype=np.float32)
        self._read(kept)

    def _read(self, kept: str) -> None:
        """What other models taught is left aside: their numbers mean something else."""
        try:
            raw = b64decode(kept, validate=True)
            made_by, until = _HEAD.unpack_from(raw)
            weights = np.frombuffer(raw, "<f2", offset=_HEAD.size).astype(np.float32)
        except (ValueError, struct.error):
            return
        if made_by == self._made_by and np.isfinite(weights).all():
            self._until, self._weights = until, weights

    def learn(self, viewings: list[Viewing]) -> str:
        """Takes in the viewings it does not know, given newest first. What Server should keep, or
        nothing while it is not worth writing."""
        new = [viewing for viewing in reversed(viewings) if viewing.at > self._until]
        titles = [viewing.title for viewing in new]
        there = ready(titles, self._embedder)
        if there:
            said = self._said([titles[i] for i in there], [new[i] for i in there])
            for row, i in zip(said, there, strict=True):
                self._weights += STEP * (new[i].gain - row @ self._weights) * row
        if not there or len(new) < WORTH_WRITING or len(there) < len(new) < WAITED_ENOUGH:
            return ""
        head = _HEAD.pack(self._made_by, max(viewing.at for viewing in new))
        return b64encode(head + self._weights.astype("<f2").tobytes()).decode()

    def foretells(self, shorts: list[Short]) -> np.ndarray:
        """How each Short would be received, next to the others: 0 is the usual one, and what a
        title without a vector gets."""
        result = np.zeros(len(shorts))
        titles = [title_text(short.title) for short in shorts]
        there = ready(titles, self._embedder)
        if there:
            said = self._said([titles[i] for i in there], [shorts[i] for i in there])
            result[there] = said @ self._weights
            result[there] -= np.median(result[there])
        return result

    def _said(self, titles: list[str], shorts: list[Short] | list[Viewing]) -> np.ndarray:
        vectors = self._embedder.embed(titles)
        seen = self._pictures.vectors([short.key for short in shorts]) if self._pictures else {}
        size = vectors.shape[1]
        channels = size + (self._pictures.size if self._pictures else 0)
        rows = np.zeros((len(titles), channels + CHANNEL_GROUPS + 1), dtype=np.float32)
        rows[:, :size] = vectors
        for row, short in zip(rows, shorts, strict=True):
            if short.key in seen:
                row[size:channels] = seen[short.key]
            if short.channel_url:
                row[channels + crc32(short.channel_url.encode()) % CHANNEL_GROUPS] = CHANNEL
        rows[:, -1] = BIAS
        if len(self._weights) != rows.shape[1]:
            self._weights = np.zeros(rows.shape[1], dtype=np.float32)
        return rows
