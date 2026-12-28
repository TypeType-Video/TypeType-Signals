"""The titles of one answer are read once, and read the same."""

import numpy as np

from recommender.embeddings import HashingEmbedder
from recommender.shorts_enough import usual
from recommender.shorts_meaning import ready
from recommender.shorts_titles import Titles

READ = ["building a chair", "aura farming", "a cat sleeps"]
UNREAD = "never read before"


class Counted(HashingEmbedder):
    """Has a vector for some titles only, and keeps what it is asked."""

    name = "counted"

    def __init__(self):
        super().__init__()
        self.embedded: list[str] = []
        self.wanted: list[str] = []

    def embed(self, texts):
        self.embedded += texts
        return super().embed(texts)

    def known(self, texts):
        return [text != UNREAD for text in texts]

    def prefetch(self, texts):
        self.wanted += texts


def test_a_title_is_read_once_however_often_it_is_asked():
    embedder = Counted()
    titles = Titles([*READ, UNREAD, *READ], embedder)
    for asked in (READ, READ[::-1], READ[:1]):
        assert np.array_equal(titles.embed(asked), HashingEmbedder().embed(asked))
    assert embedder.embedded == READ
    assert titles.name == "counted"


def test_a_title_without_a_vector_is_left_out_and_asked_for_once():
    embedder = Counted()
    titles = Titles([*READ, UNREAD], embedder)
    assert ready([UNREAD, *READ], titles) == [1, 2, 3]
    assert ready([UNREAD, *READ], titles) == [1, 2, 3]
    assert embedder.wanted == [UNREAD]


def test_other_texts_go_to_the_real_embedder():
    embedder = Counted()
    titles = Titles(READ, embedder)
    assert ready(["farming", UNREAD], titles) == [0]
    assert np.array_equal(titles.embed(["farming"]), HashingEmbedder().embed(["farming"]))
    assert embedder.wanted == [UNREAD]


def test_an_embedder_that_reads_at_once_has_every_title():
    assert ready(READ, Titles(READ, HashingEmbedder())) == [0, 1, 2]
    assert Titles([], HashingEmbedder()).embed([]).shape[0] == 0


def test_what_is_usual_is_measured_like_percentiles():
    for size in (1, 2, 7, 1000):
        likeness = np.random.default_rng(size).normal(size=size).astype(np.float32)
        low, middle, high = np.percentile(likeness, (25, 50, 75))
        assert np.isclose(usual(likeness), middle + 0.4 * (high - low), atol=1e-6)
