"""Which viewings speak for a Short, and how much: attention over the last ones.

Each candidate questions every viewing. Those that resemble it answer, louder when they are recent
or from its channel, and what they say depends on how they were received. A viewing may also have
nothing to say, which is learned too. How loud is not set by hand: 349 numbers learned from the
viewings of 7,176 people (KuaiRec, see THIRD_PARTY_NOTICES.md). They know nothing of subjects,
so they work with any title model and any language. Tried on people and videos never seen in
training, added to the sums of shorts.py: 2.7 points of AUC more for 147 other people, 1.4 on
three months of a YouTube account (2026-12-28). A larger model that learned subjects did better at
home and worse on YouTube.
"""

import json
from importlib.resources import files

import numpy as np

from .contract_shorts import Short
from .embeddings import Embedder
from .shorts_meaning import ready
from .shorts_taste import Taste, Viewing, title_text

LAST = 150
# As much as in the trial: one for the sums to 0.6 of theirs.
WEIGHT = 1.7
SKIPPED = -0.4
LEAST_GAIN = -0.5


class Attention:
    def __init__(self, weights: dict):
        self._sharp = _numbers(weights["sharpness"])
        self._age = _numbers(weights["age"])
        self._same = _numbers(weights["same_channel"])
        self._nothing = _numbers(weights["nothing"])
        self._value = Layers(weights["value"])
        self._last = Layers(weights["last"])

    def __call__(self, likeness: np.ndarray, same: np.ndarray, viewings: list[Viewing]):
        """One number per candidate (rows) from its likeness to each viewing (columns)."""
        gain = np.maximum([v.gain for v in viewings], LEAST_GAIN)
        days = np.array([v.days for v in viewings])
        ages = np.stack(
            [np.log1p([v.since for v in viewings]), np.log1p(days), days > 1],
            axis=1,
            dtype=np.float32,
        )
        told = self._value(np.stack([gain, gain > 0, gain <= SKIPPED], axis=1, dtype=np.float32))
        heard = (
            likeness[:, None] * self._sharp[:, None]
            + (ages @ self._age.T).T[None]
            + same[:, None] * self._same[:, None]
        )
        nothing = np.broadcast_to(self._nothing[None, :, None], (*heard.shape[:2], 1))
        shares = _softmax(np.concatenate([heard, nothing], axis=2))
        said = (shares[:, :, :-1] * told.T[None]).sum(axis=2)
        channel = np.stack(
            [np.clip(same @ gain, -3, 3), np.minimum(same.sum(axis=1), 3)],
            axis=1,
        )
        return self._last(np.concatenate([said, shares[:, :, -1], channel], axis=1))[:, 0]


class Layers:
    def __init__(self, weights: dict):
        self._w1, self._b1 = _numbers(weights["w1"]), _numbers(weights["b1"])
        self._w2, self._b2 = _numbers(weights["w2"]), _numbers(weights["b2"])

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return _gelu(x @ self._w1.T + self._b1) @ self._w2.T + self._b2


def _numbers(rows: list) -> np.ndarray:
    return np.array(rows, dtype=np.float32)


def _softmax(x: np.ndarray) -> np.ndarray:
    raised = np.exp(x - x.max(axis=2, keepdims=True))
    return raised / raised.sum(axis=2, keepdims=True)


def _gelu(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x**3)))


LEARNED = Attention(json.loads(files(__package__).joinpath("shorts_attention.json").read_text()))


def attention(shorts: list[Short], taste: Taste, embedder: Embedder) -> np.ndarray:
    """What the last viewings say of each candidate, next to the others: 0 is the usual one, and
    what a title without a vector gets."""
    result = np.zeros(len(shorts))
    viewings = taste.viewings[:LAST]
    viewings = [viewings[i] for i in ready([v.title for v in viewings], embedder)]
    titles = [title_text(short.title) for short in shorts]
    given = ready(titles, embedder)
    if not viewings or not given:
        return result
    likeness = (
        embedder.embed([titles[i] for i in given]) @ embedder.embed([v.title for v in viewings]).T
    )
    channels = np.array([v.channel_url for v in viewings])
    own = np.array([shorts[i].channel_url for i in given])
    same = ((own[:, None] == channels[None]) & (own[:, None] != "")).astype(np.float32)
    said = LEARNED(likeness, same, viewings)
    result[given] = WEIGHT * (said - np.median(said))
    return result
