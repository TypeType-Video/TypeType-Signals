"""The next Shorts: what is liked comes back, what is refused goes, and some is always new."""

from collections import Counter

import msgspec
import numpy as np
import pytest

from recommender.contract_shorts import FinishedVideo
from recommender.shorts import CHANNEL_GAP, LIKED_MOST, VIEWS_WEIGHT, next_shorts, scored
from recommender.shorts_meaning import Meaning
from recommender.shorts_memory import Memory
from recommender.shorts_taste import taste_of

from .shorts_factories import SUBJECTS, NoVectors, Subjects, asked, played, shelf, short

BY_SUBJECT = tuple((name,) for name in SUBJECTS)


@pytest.fixture(params=["with a model", "without a model"])
def embedder(request):
    return Subjects(*BY_SUBJECT) if request.param == "with a model" else NoVectors()


def subjects(answer, request) -> Counter:
    of = {s.url: s.subject for s in request.candidates}
    return Counter(of[v.url] for v in answer.videos)


def test_what_is_played_whole_comes_back_and_the_rest_does_not_take_over(embedder):
    request = asked(watches=played("chess", 1, 0.05) + played("wood", 5, 1.0), limit=10)
    given = subjects(next_shorts(request, embedder), request)
    assert 3 <= given["wood"] <= 9
    assert len(given) >= 3


def test_what_is_skipped_or_refused_goes(embedder):
    for watches in (played("wood", 6, 0.05), played("wood", 2, 0.05, refused=True)):
        request = asked(watches=played("chess", 5, 0.6) + watches, limit=20)
        assert subjects(next_shorts(request, embedder), request)["wood"] <= 1


def test_a_change_of_mind_is_followed_within_a_page_or_two(embedder):
    liked = asked(watches=played("wood", 40, 1.0), limit=10)
    changed = asked(watches=played("wood", 40, 1.0) + played("wood", 8, 0.03, start=200), limit=10)
    before = subjects(next_shorts(liked, embedder), liked)["wood"]
    assert subjects(next_shorts(changed, embedder), changed)["wood"] <= before / 2


def test_only_what_was_offered_is_given_and_never_twice(embedder):
    request = asked(watches=played("wood", 5, 1.0), limit=60)
    urls = [v.url for v in next_shorts(request, embedder).videos]
    assert len(urls) == len(set(urls)) == 60
    assert set(urls) <= {s.url for s in request.candidates}


def test_a_channel_waits_for_its_turn_even_from_one_request_to_the_next(embedder):
    busy = [short("wood", i, channel_url="https://www.youtube.com/channel/busy") for i in range(30)]
    request = asked(candidates=busy + shelf(), recent=[busy.pop()], limit=CHANNEL_GAP - 1)
    channels = {s.url: s.channel_url for s in request.candidates}
    given = [channels[v.url] for v in next_shorts(request, embedder).videos]
    assert "https://www.youtube.com/channel/busy" not in given


def test_a_channel_is_never_given_twice_in_a_row_even_alone(embedder):
    only = [short("wood", i, channel_url="https://www.youtube.com/channel/only") for i in range(9)]
    assert len(next_shorts(asked(candidates=only, limit=6), embedder).videos) == 1


def test_a_liked_subject_never_fills_the_whole_page(embedder):
    request = asked(candidates=shelf(40), watches=played("wood", 60, 1.0), limit=30)
    assert subjects(next_shorts(request, embedder), request)["wood"] <= 24


def test_views_only_settle_between_shorts_liked_about_as_much(embedder):
    known = asked(watches=played("wood", 5, 1.0) + played("chess", 5, 0.05))
    unseen = given_to(known, lambda s: 0, embedder)
    famous = given_to(known, lambda s: 0 if s.subject == "wood" else 10**12, embedder)
    assert (famous - unseen).max() == pytest.approx(VIEWS_WEIGHT)
    wood = np.array([s.subject == "wood" for s in known.candidates])
    assert famous[wood].min() > famous[~wood].max()


def given_to(request, views, embedder):
    shown = [msgspec.structs.replace(s, views=views(s)) for s in request.candidates]
    request = msgspec.structs.replace(request, candidates=shown)
    taste = taste_of(request)
    memory = Memory("", embedder)
    pool = scored(request, taste, Meaning(request, taste, embedder), embedder, memory)
    return np.array([s.score for s in pool])


def test_someone_new_is_shown_many_subjects(embedder):
    request = asked(finished=[FinishedVideo(title="wood moment")] * 5, limit=10)
    assert len(subjects(next_shorts(request, embedder), request)) >= 5


def test_followed_channels_stay_a_small_part(embedder):
    followed = [short("wood", 500 + i, followed=True) for i in range(40)]
    request = asked(candidates=followed + shelf(), watches=played("wood", 5, 1.0), limit=20)
    urls = {s.url for s in followed}
    assert sum(v.url in urls for v in next_shorts(request, embedder).videos) <= 2


def test_two_visits_differ_and_the_same_request_does_not(embedder):
    def given(seed: int) -> list[str]:
        request = asked(watches=played("wood", 3, 1.0), seed=seed, limit=20)
        return [v.url for v in next_shorts(request, embedder).videos]

    assert given(1) == given(1)
    assert len(set(given(1)) & set(given(2))) < 14


def test_subjects_added_by_hand_come_and_hidden_ones_go(embedder):
    added = asked(interests=["guitar"], limit=10)
    assert subjects(next_shorts(added, embedder), added)["guitar"] >= 2
    hidden = asked(hidden=["guitar moment"], watches=played("chess", 5, 0.6), limit=30)
    assert subjects(next_shorts(hidden, embedder), hidden)["guitar"] <= 1


def test_every_short_says_why_it_is_there(embedder):
    followed = short("space", 900, followed=True, gain=1)
    request = asked(candidates=[followed, *shelf()], watches=played("wood", 5, 1.0), limit=20)
    reasons = {v.url: v.reason for v in next_shorts(request, embedder).videos}
    kinds = {r.kind for r in reasons.values()}
    assert "discovery" in kinds
    assert kinds & {"taste", "subject"}
    liked = [r for u, r in reasons.items() if "/wood" in u]
    assert all(r.kind in ("taste", "subject") and "wood" in r.about for r in liked)


def test_nothing_offered_gives_nothing(embedder):
    answer = next_shorts(asked(candidates=[], watches=played("wood", 5, 1.0)), embedder)
    assert answer.videos == []


def test_half_of_the_shorts_come_from_channels_never_liked_when_there_are_some(embedder):
    channels = [f"https://www.youtube.com/channel/loved{i}" for i in range(8)]
    loved = [short("wood", 200 + i, channel_url=channels[i % 8]) for i in range(80)]
    watches = [w for channel in channels for w in played("wood", 3, 1.0, channel_url=channel)]
    request = asked(candidates=loved + shelf(), watches=watches, limit=20)
    of = {s.url: s.channel_url for s in request.candidates}
    given = [of[v.url] in channels for v in next_shorts(request, embedder).videos]
    assert all(sum(given[i : i + 10]) <= LIKED_MOST for i in range(11))
    only = msgspec.structs.replace(request, candidates=loved)
    assert len(next_shorts(only, embedder).videos) == 20


def test_a_short_whose_views_are_not_told_is_not_taken_for_one_nobody_watched(embedder):
    request = asked(watches=played("wood", 5, 1.0))
    untold, none, million = (given_to(request, lambda s, n=n: n, embedder) for n in (-1, 0, 10**6))
    assert (untold - none).min() > VIEWS_WEIGHT / 2
    assert (million - untold).min() > 0
