"""A subject someone had enough of, however long they liked it."""

import numpy as np
import pytest

from recommender import shorts as page
from recommender.shorts import next_shorts
from recommender.shorts_enough import had_enough
from recommender.shorts_taste import Viewing

from .shorts_factories import SUBJECTS, NoVectors, Subjects, asked, played, shelf, short

MODEL = Subjects(*((name,) for name in SUBJECTS))


def seen(about, gain, subject=""):
    return Viewing(f"{about} n1", "", subject, gain, 0)


def enough(shorts, viewings, model=MODEL):
    # Other viewings, so that some titles are less alike than others.
    others = [seen(about, 0.1) for about in SUBJECTS for _ in range(2)]
    others += [short(about, 1, subject="") for about in SUBJECTS]
    return had_enough(shorts + others[16:], viewings + others[:16], model)[: len(shorts)]


@pytest.mark.parametrize(
    ("newest_first", "expected"),
    [
        ([-0.5, 1, 1], 0),
        ([-0.5, -0.5, 1, 1], 0.5),
        ([-0.5, -0.5, -0.5, 1, 1, 1, 1, 1, 1], 1),
        ([-0.5, 1, -0.5, 1, -0.5], 0),
        ([-2, 1, 1, 1, 1], 1),
        ([1, 1, 1, -2], 1),
        ([1, 1, 1, 1, -2], 0.5),
        ([1, 1, 1, 1, 1, -2], 0),
        ([1, 1, 1, 1], 0),
    ],
)
def test_skips_in_a_row_or_one_refusal_are_enough(newest_first, expected):
    viewings = [seen("wood", gain) for gain in newest_first]
    assert enough([short("wood", 9, subject="")], viewings)[0] == expected


def test_only_what_resembles_it_or_was_found_under_it_is_over():
    shorts = [short("trains", 1, subject=subject) for subject in ("", "wood", "trains")]
    assert list(enough(shorts, [seen("wood", -2, "wood")])) == [0, 1, 0]
    assert list(enough(shorts, [seen("wood", -2, "wood")], NoVectors())) == [0, 1, 0]


def test_nothing_is_over_for_someone_new():
    assert list(had_enough([short("wood", 1)], [], MODEL)) == [0]


def test_what_was_liked_for_weeks_leaves_within_a_page(monkeypatch):
    def loves_wood(self, shorts):
        return np.array([1.0 * (s.subject == "wood") for s in shorts])

    monkeypatch.setattr(page.Memory, "foretells", loves_wood)
    watches = played("wood", 40, 1.0)
    tired = watches + played("wood", 3, 0.04, start=200)
    woods = [sum("wood" in v.url for v in picks(w).videos) for w in (watches, tired)]
    assert woods[0] >= 3
    assert woods[1] <= 1


def picks(watches):
    return next_shorts(asked(candidates=shelf(20), watches=watches, limit=8), MODEL)
