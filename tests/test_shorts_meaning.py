"""What the meaning of titles adds, and what happens while the model is late or away."""

from collections import Counter

from recommender.shorts import next_shorts
from recommender.shorts_taste import Taste, taste_of, title_text
from recommender.shorts_wanted import (
    MAX_CHANNELS,
    MAX_SUBJECTS,
    wanted_channels,
    wanted_subjects,
)

from .shorts_factories import NoVectors, Subjects, asked, played, shelf, short


def test_a_title_in_another_language_is_recognised():
    foreign = short("holz", 1, title="Holz verbinden", subject="")
    request = asked(
        candidates=[*shelf(3, ("chess", "cats", "trains")), foreign],
        watches=played("wood", 6, 1.0),
        limit=3,
    )
    model = Subjects(("wood", "holz", "Holz"), ("chess",), ("cats",), ("trains",))
    picked = {v.url: v.reason for v in next_shorts(request, model).videos}
    assert picked[foreign.url].kind == "taste"
    assert "wood" in picked[foreign.url].about


def test_titles_without_a_vector_are_asked_for_in_the_background():
    model = NoVectors()
    request = asked(watches=played("wood", 2, 1.0), limit=5)
    assert len(next_shorts(request, model).videos) == 5
    assert title_text(request.candidates[0].title) in model.asked


def test_hashtags_are_read_as_words_and_empty_ones_left_out():
    assert title_text("#guitar #solo #shorts #viral") == "guitar solo"
    assert title_text("#shorts #viral") == "#shorts #viral"


def test_what_is_liked_is_asked_for_and_what_is_skipped_is_not():
    request = asked(watches=played("cats", 5, 0.05) + played("wood", 5, 1.0))
    taste = taste_of(request)
    wanted = wanted_subjects(taste, NoVectors())
    assert wanted[0] == "wood"
    assert "cats" not in wanted
    assert len(wanted) <= MAX_SUBJECTS
    channels = wanted_channels(taste, [], 1)
    assert channels
    assert all("wood" in c for c in channels)


def test_every_liked_channel_gets_its_turn_the_most_liked_oftener():
    taste = Taste()
    taste.channels.update({f"https://www.youtube.com/channel/{i}": 0.1 for i in range(100)})
    taste.channels |= {"https://www.youtube.com/channel/best": 1.0, "/skipped": -0.5}
    draws = [wanted_channels(taste, [], seed) for seed in range(60)]
    counts = Counter(channel for drawn in draws for channel in drawn)
    assert all(len(set(drawn)) == MAX_CHANNELS for drawn in draws)
    assert len(counts) == 101
    assert counts.most_common(1)[0][0].endswith("best")
    assert "/skipped" not in counts


def test_half_of_the_channels_asked_for_were_liked_before_the_last_viewings():
    before = [f"https://www.youtube.com/channel/before{i}" for i in range(60)]
    watches = [w for i in range(5) for w in played("wood", 12, 1.0, start=100 * i)]
    taste = taste_of(asked(watches=watches, channels=before))
    draws = [wanted_channels(taste, before, seed) for seed in range(60)]
    assert all(len(set(drawn)) == MAX_CHANNELS for drawn in draws)
    assert all(len(set(drawn) & set(before)) == MAX_CHANNELS // 2 for drawn in draws)
    assert set(before) <= {channel for drawn in draws for channel in drawn}
    assert len(wanted_channels(Taste(), before, 1)) == MAX_CHANNELS


def test_a_channel_liked_before_the_last_viewings_comes_back():
    old = "https://www.youtube.com/channel/old"
    new = [short("space", number, channel_url=old if number == 7 else "") for number in range(12)]
    request = asked(candidates=new, watches=played("wood", 6, 1.0), channels=[old], limit=1)
    answer = next_shorts(request, NoVectors())
    assert old in answer.channels
    assert answer.videos[0].url == new[7].url
    assert answer.videos[0].reason.kind == "channel"


def test_a_word_that_says_little_of_its_titles_is_not_searched_for():
    watches = played("bread", 4, 1.0)
    for watch in watches:
        watch.title = "easy bread at home"
    model = Subjects(("bread",), ("chess",))
    wanted = wanted_subjects(taste_of(asked(watches=watches)), model)
    assert "bread" in wanted
    assert not {"easy", "home"} & set(wanted)


def test_a_viewing_is_judged_against_shorts_as_long():
    """Ten seconds of a minute is a skip, ten seconds of eleven is not."""
    whole, skipped = played("wood", 1, 1.0)[0], played("cats", 1, 1.0)[0]
    whole.duration_s, whole.watched_s = 11, 10
    skipped.duration_s, skipped.watched_s = 60, 10
    taste = taste_of(asked(watches=[whole, skipped]))
    assert taste.subjects["wood"] > 0 > taste.subjects["cats"]


def test_a_viewing_without_a_length_teaches_nothing():
    watch = played("wood", 1, 1.0)[0]
    watch.duration_s = 0
    assert taste_of(asked(watches=[watch])).learned == 0


def test_an_old_habit_is_forgotten_as_fast_as_a_new_one():
    for many in (20, 250):
        watches = played("wood", many, 1.0) + played("wood", 8, 0.03, start=900)
        assert taste_of(asked(watches=watches)).subjects["wood"] < 0
