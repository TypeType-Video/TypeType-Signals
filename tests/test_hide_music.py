from recommender import engine
from recommender.contract import Overrides, Source
from recommender.contract_rank import RankRequest

from .factories import channel, group, snapshot, subscription, video, watched
from .test_signals import history

HALF = "https://www.youtube.com/watch?v=half"


def candidates():
    return [
        group(
            Source(kind="videos", urls=[HALF], limit=1, ref="continue"),
            [video("half", "chef", title="Cooking a whole fish", music=True)],
        ),
        group(
            Source(kind="related", video_url="https://www.youtube.com/watch?v=now", limit=20),
            [
                video(f"r{i}", f"new{i}", title="Winter camping in the snowy forest", music=i < 6)
                for i in range(12)
            ],
        ),
        group(
            Source(kind="subscription_feed", limit=60),
            [video(f"s{i}", "sub", age_h=i, music=i % 2 == 0) for i in range(20)],
        ),
        group(
            Source(kind="trending", limit=30),
            [video(f"t{i}", f"trend{i}", views=10**8, music=i < 15) for i in range(20)],
        ),
    ]


def page(hide_music: bool):
    snap = snapshot(
        "signals",
        {"random_enabled": False, "trending_share": 0.1},
        history=history(),
        subscriptions=[subscription("sub")],
        overrides=Overrides(hide_music=hide_music),
    )
    return engine.rank(RankRequest(snapshot=snap, candidates=candidates(), trace=True))


def music_urls():
    return {v.url for g in candidates() for v in g.videos if v.music}


def test_music_stays_when_the_person_did_not_ask():
    result = page(hide_music=False)
    shown = {v.url for row in result.rows for v in row.videos}
    assert shown & music_urls()
    assert not [d for d in result.trace.dropped if d.why == "music"]


def test_hidden_music_leaves_the_page_but_not_the_row_to_resume():
    result = page(hide_music=True)
    by_row = {row.reason.kind: [v.url for v in row.videos] for row in result.rows}
    assert by_row["continue"] == [HALF]
    elsewhere = {v.url for row in result.rows if row.reason.kind != "continue" for v in row.videos}
    assert elsewhere and not elsewhere & music_urls()
    dropped = {d.url for d in result.trace.dropped if d.why == "music"}
    assert dropped == music_urls() - {HALF}


def test_hiding_music_gives_the_page_of_the_same_candidates_without_it():
    without = [
        group(g.source, [v for v in g.videos if not v.music or v.url == HALF]) for g in candidates()
    ]
    snap = snapshot(
        "signals",
        {"random_enabled": False, "trending_share": 0.1},
        history=history(),
        subscriptions=[subscription("sub")],
    )
    expected = engine.rank(RankRequest(snapshot=snap, candidates=without, trace=True))
    rows = [(row.id, [v.url for v in row.videos]) for row in page(hide_music=True).rows]
    assert rows == [(row.id, [v.url for v in row.videos]) for row in expected.rows]


def test_nothing_is_asked_about_the_music_the_person_watched():
    song = "https://www.youtube.com/watch?v=songwatched"
    listened = watched("songwatched", "band", title="A song", ago_h=0.2, music=True)

    def asked(hide_music: bool):
        snap = snapshot(
            "signals",
            {"random_enabled": False},
            history=[*history(), listened],
            overrides=Overrides(hide_music=hide_music),
        )
        sources = engine.plan(snap).sources
        related = [s.video_url for s in sources if s.kind == "related"]
        return related, [s.channel_url for s in sources if s.kind == "channel_videos"]

    related, channels = asked(hide_music=False)
    assert song in related and channel("band") in channels
    related, channels = asked(hide_music=True)
    assert related and song not in related
    assert channels and channel("band") not in channels
