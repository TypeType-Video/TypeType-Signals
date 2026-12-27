"""Words that mislead: taken alone, in another language, or hashtags in place of a title."""

import numpy as np
import pytest

from recommender.shorts import next_shorts
from recommender.shorts_language import language_of
from recommender.shorts_taste import nameless, taste_of
from recommender.shorts_wanted import wanted_subjects
from recommender.shorts_words import senses

from .shorts_factories import NoVectors, Subjects, asked, played, shelf, short

AURA = {
    "aura farming": (1, 0),
    "aura": (0.7, 0.71),
    "farming": (0.2, 0.98),
    "tractor farming": (0, 1),
}


class Aura(Subjects):
    def embed(self, texts):
        rows = [AURA.get(text.lower(), (0, 0)) for text in texts]
        return np.array([(*row, 1 - max(row)) for row in rows], dtype=np.float32)


def watched(title, count=1, share=1.0):
    watches = played("x", count, share)
    for watch in watches:
        watch.title, watch.subject = title, ""
    return watches


def test_a_word_counts_for_what_it_shares_with_its_title():
    taste = taste_of(asked(watches=watched("Aura farming", 3)))
    told = senses({"aura", "farming", "chess"}, taste, Aura())
    assert told["aura"] == 1
    assert told["farming"] == 0
    assert "chess" not in told
    assert senses({"aura"}, taste, NoVectors()) == {}


def test_a_meme_brings_no_tractor():
    tractor = short("t", 1, title="Tractor farming", subject="")
    more = short("a", 1, title="Aura", subject="")
    request = asked(candidates=[tractor, more], watches=watched("Aura farming", 3), limit=1)
    assert next_shorts(request, Aura()).videos[0].url == more.url


def test_two_words_are_asked_for_when_one_says_something_else():
    taste = taste_of(asked(watches=watched("Aura farming", 3)))
    assert wanted_subjects(taste, [], Aura()) == ["aura farming"]


@pytest.mark.parametrize(
    ("title", "language"),
    [
        ("How to cook the best rice", "en"),
        ("ISSO FOI IMPRESSIONANTE 😯 #shorts", "pt"),
        ("C’est la vie dans les montagnes", "fr"),
        ("Cómo hacer pan en casa", "es"),
        ("手作りの木の椅子", "ja"),
        ("Топим печку", "ru"),
        ("AURA FARMING", ""),
        ("#aura #farming", ""),
    ],
)
def test_the_language_of_a_title(title, language):
    assert language_of(title) == language


def test_a_language_never_liked_stays_behind_once_theirs_are_known():
    english = watched("This is how you do the thing", 4)
    portuguese = "ISSO FOI IMPRESSIONANTE"
    assert not taste_of(asked(watches=english[:3])).foreign(portuguese)
    skipped = watched(portuguese, 1, 0.03)
    assert taste_of(asked(watches=english + skipped)).foreign(portuguese)
    assert not taste_of(asked(watches=english + watched(portuguese))).foreign(portuguese)


def test_hashtags_alone_go_last_among_equals():
    assert nameless("#aura #farming")
    assert nameless("")
    assert not nameless("😂 lol #meme")
    tags = [short("wood", i, title=f"#wood{i}") for i in range(6)]
    titled = shelf(6, ("wood",))
    picked = next_shorts(asked(candidates=tags + titled, limit=4), NoVectors()).videos
    assert {v.url for v in picked} <= {s.url for s in titled} | {tags[0].url}
