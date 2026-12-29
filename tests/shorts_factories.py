"""Shorts, viewings and embedders for the tests of `/v1/shorts/next`."""

import numpy as np

from recommender.contract_shorts import Short, ShortsRequest, ShortWatch

from .factories import NOW

SUBJECTS = ("wood", "chess", "cats", "trains", "guitar", "bread", "space", "fishing")
MINUTE = 60_000


def short(about: str, number: int, **fields) -> Short:
    return Short(
        url=f"https://www.youtube.com/shorts/{about}{number}",
        title=fields.pop("title", f"{about} n{number}"),
        channel_url=fields.pop("channel_url", f"https://www.youtube.com/channel/{about}{number}"),
        subject=fields.pop("subject", about),
        **fields,
    )


def shelf(each: int = 12, subjects: tuple[str, ...] = SUBJECTS) -> list[Short]:
    return [short(subject, number) for number in range(each) for subject in subjects]


def played(subject: str, count: int, share: float, start: int = 100, **fields) -> list[ShortWatch]:
    """Viewings of 20-second Shorts of a subject, the oldest first."""
    channel = fields.pop("channel_url", "")
    return [
        ShortWatch(
            title=f"{subject} n{start + i}",
            channel_url=channel or f"https://www.youtube.com/channel/{subject}{start + i}",
            subject=subject,
            duration_s=20,
            watched_s=20 * share,
            at=NOW - (count - i) * MINUTE,
            **fields,
        )
        for i in range(count)
    ]


def asked(**fields) -> ShortsRequest:
    fields.setdefault("candidates", shelf())
    return ShortsRequest(now=NOW, **fields)


class Subjects:
    """Titles that name the same subject have the same vector, whatever the language."""

    def __init__(self, *groups: tuple[str, ...]):
        self._groups = groups
        self.asked: list[str] = []

    def known(self, texts: list[str]) -> list[bool]:
        return [True] * len(texts)

    def prefetch(self, texts: list[str]) -> None:
        self.asked += texts

    def embed(self, texts: list[str]) -> np.ndarray:
        vectors = np.zeros((len(texts), len(self._groups) + 64), dtype=np.float32)
        for row, text in enumerate(texts):
            group = next(
                (i for i, words in enumerate(self._groups) if any(w in text for w in words)), None
            )
            place = group if group is not None else len(self._groups) + sum(text.encode()) % 64
            vectors[row, place] = 1
        return vectors


class NoVectors(Subjects):
    """A model that is away, or late: every title is still to come."""

    def known(self, texts: list[str]) -> list[bool]:
        return [False] * len(texts)

    def embed(self, texts: list[str]) -> np.ndarray:
        assert not texts, "a request must never wait for the model"
        return np.zeros((0, 1), dtype=np.float32)
