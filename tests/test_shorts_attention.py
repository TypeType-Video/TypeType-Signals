"""The attention over the last viewings, and the channels someone likes coming back."""

import numpy as np

from recommender.contract_shorts import Short
from recommender.shorts import CHANNEL_GAP, LIKED_GAP, next_shorts
from recommender.shorts_attention import LEARNED, attention
from recommender.shorts_taste import Viewing, taste_of

from .shorts_factories import SUBJECTS, NoVectors, Subjects, asked, played, shelf, short

MODEL = Subjects(*((name,) for name in SUBJECTS))


def said(gains, likeness, same=0.0, days=0.0):
    viewings = [Viewing("", "", gain, since, days) for since, gain in enumerate(gains)]
    rows = np.array([likeness, [0.25] * len(gains)], dtype=np.float32)
    channel = np.array([[same] * len(gains), [0.0] * len(gains)], dtype=np.float32)
    alike, other = LEARNED(rows, channel, viewings)
    return alike - other


def test_what_resembles_a_liked_short_is_put_forward_and_a_skipped_one_back():
    assert said([1, 1, 1], [0.8, 0.8, 0.8]) > 0
    assert said([-0.5, -0.5, -0.5], [0.8, 0.8, 0.8]) < 0


def test_the_last_viewing_speaks_louder_than_an_old_one():
    many = [0.1] * 30
    newest, oldest = [1, *many], [*many, 1]
    assert said(newest, [0.8] + [0.25] * 30) > said(oldest, [0.25] * 30 + [0.8])


def test_the_channel_of_a_liked_short_counts():
    assert said([1, 1], [0.25, 0.25], same=1.0) > 0


def test_a_refusal_is_heard_as_a_skip_since_nobody_refused_in_training():
    assert np.isclose(said([-2], [0.8]), said([-0.5], [0.8]))


def test_without_vectors_or_viewings_it_says_nothing():
    known = asked(watches=played("wood", 5, 1.0))
    assert not attention(known.candidates, taste_of(known), NoVectors()).any()
    assert not attention(known.candidates, taste_of(asked()), MODEL).any()
    assert attention(known.candidates, taste_of(known), MODEL).any()


def test_only_a_liked_channel_comes_back_soon():
    channel = "https://www.youtube.com/channel/one"
    own: list[Short] = [short("wood", 900 + i, channel_url=channel) for i in range(8)]
    others = shelf(8, tuple(name for name in SUBJECTS if name != "wood"))
    watches = played("wood", 6, 1.0)
    for watches_channel, gap in ((channel, LIKED_GAP), ("", CHANNEL_GAP)):
        for watch in watches:
            watch.channel_url = watches_channel
        answer = next_shorts(asked(candidates=own + others, watches=watches, limit=24), MODEL)
        urls = {s.url for s in own}
        places = [i for i, video in enumerate(answer.videos) if video.url in urls]
        assert len(places) > 1
        assert min(b - a for a, b in zip(places, places[1:], strict=False)) == gap + 1
