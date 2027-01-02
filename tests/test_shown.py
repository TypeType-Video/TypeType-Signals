"""The home does not show the same videos again and again. All data here is made up."""

import pytest

from recommender import engine
from recommender.contract import ShownVideo, Source
from recommender.contract_rank import RankRequest

from .factories import group, snapshot, subscription, video, watched

CREATORS = [f"c{i}" for i in range(20)]
ALGORITHMS = ["signals", "signals-mix", "signals-channels", "signals-videos", "discovery"]


def candidates() -> list:
    feed = [
        video(f"{name}-{i}", name, title=f"Winter camping in the forest {i}", age_h=24 * i + n)
        for n, name in enumerate(CREATORS)
        for i in range(8)
    ]
    found = [
        video(f"new{i}", f"n{i}", title=f"Winter camping in the forest, day {i}")
        for i in range(120)
    ]
    return [
        group(Source(kind="subscription_feed", limit=160), feed),
        group(Source(kind="search", query="winter camping", limit=120), found),
    ]


def visit(algorithm: str, seed: int, shown) -> list[str]:
    snap = snapshot(
        algorithm,
        history=[
            watched(f"w{i}", CREATORS[i % 8], title=f"Winter camping shelter {i}", ago_h=200 + i)
            for i in range(24)
        ],
        subscriptions=[subscription(name) for name in CREATORS],
        shown=list(shown),
    )
    snap.context.seed = seed
    result = engine.rank(RankRequest(snapshot=snap, candidates=candidates()))
    return [v.url for row in result.rows for v in row.videos]


@pytest.mark.parametrize("algorithm", ALGORITHMS)
def test_the_next_visit_opens_on_videos_never_shown(algorithm):
    first = visit(algorithm, 1, [])
    second = visit(algorithm, 2, [ShownVideo(video_url=url) for url in first[:30]])
    assert len(second) == len(first)
    assert not set(second[:8]) & set(first[:30])


@pytest.mark.parametrize("algorithm", ALGORITHMS)
def test_a_page_stays_full_once_everything_was_shown(algorithm):
    every = [ShownVideo(video_url=v.url, times=3) for g in candidates() for v in g.videos]
    assert len(visit(algorithm, 1, every)) == len(visit(algorithm, 1, []))


@pytest.mark.parametrize("algorithm", ALGORITHMS)
def test_the_page_keeps_changing_after_many_visits(algorithm):
    shown: dict[str, ShownVideo] = {}
    before: set[str] = set()
    for seed in range(40):
        page = visit(algorithm, seed, shown.values())[:30]
        if seed >= 30:
            assert len(set(page) & before) <= 15
        before = set(page)
        for earlier in shown.values():
            earlier.pages_ago += 1
        for url in page:
            times = shown[url].times if url in shown else 0
            shown[url] = ShownVideo(video_url=url, times=times + 1)


def test_a_new_video_does_not_open_every_page():
    """Everything else was shown many times: it opens one page, then leaves its place."""
    first = visit("signals-channels", 1, [])
    new = first[0]
    shown = [
        ShownVideo(video_url=v.url, times=8, pages_ago=4)
        for g in candidates()
        for v in g.videos
        if v.url != new
    ]
    assert visit("signals-channels", 1, shown)[0] == new
    assert new not in visit("signals-channels", 1, [*shown, ShownVideo(video_url=new)])[:8]


def test_the_videos_shown_longest_ago_come_back_first():
    first = visit("signals-channels", 1, [])
    shown = [
        ShownVideo(video_url=v.url, times=5, pages_ago=0 if v.url in first[:10] else 3)
        for g in candidates()
        for v in g.videos
    ]
    assert not set(visit("signals-channels", 1, shown)[:10]) & set(first[:10])
