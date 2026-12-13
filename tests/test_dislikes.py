"""What a dislike changes on a page. All data here is made up."""

from recommender import engine
from recommender.contract import Source, VideoRef
from recommender.contract_rank import RankRequest
from recommender.dislikes import TITLES_NOW, Dislikes
from recommender.embeddings import HashingEmbedder

from .factories import channel, group, snapshot, subscription, video, watched

FOREST = "Winter camping shelter in the forest"


def history():
    items = [watched(f"w{i}", "wild", title=f"{FOREST} {i}", ago_h=24 * (i + 2)) for i in range(3)]
    items += [
        watched(f"c{i}", "chef", title=f"Street food noodles Bangkok {i}", ago_h=24 * (i + 2))
        for i in range(3)
    ]
    return [watched("bad", "shouty", title="Loud prank compilation", ago_h=0.5), *items]


def disliked(id: str, channel_name: str = "", title: str = "", at: int = 1) -> VideoRef:
    return VideoRef(
        id=f"dislike:{id}",
        video_url=f"https://www.youtube.com/watch?v={id}",
        channel_url=channel(channel_name) if channel_name else "",
        title=title,
        added_at=at,
    )


def liked(id: str, channel_name: str) -> VideoRef:
    return VideoRef(
        id=f"like:{id}",
        video_url=f"https://www.youtube.com/watch?v={id}",
        channel_url=channel(channel_name),
    )


def totals(algorithm: str, videos: list, parameters: dict | None = None, **fields) -> dict:
    source = Source(kind="related", video_url="x", limit=20, ref="history:w0")
    if algorithm == "signals-channels":
        source = Source(kind="subscription_feed", limit=20)
    snap = snapshot(algorithm, {"random_enabled": False} | (parameters or {}), **fields)
    request = RankRequest(snapshot=snap, candidates=[group(source, videos)], trace=True)
    return {s.url[-2:]: s for s in engine.rank(request).trace.scores}


def test_a_disliked_video_is_forgotten_even_watched_to_the_end():
    plan = lambda **f: engine.plan(snapshot("signals", history=history(), **f)).sources  # noqa: E731
    assert any(s.ref == "history:bad" for s in plan())
    after = plan(dislikes=[disliked("bad", "shouty")])
    assert all(s.ref != "history:bad" for s in after)
    assert all(s.channel_url != channel("shouty") for s in after)
    profile = engine.profile(
        snapshot("signals", history=history(), dislikes=[disliked("bad", "shouty")])
    )
    assert all(b.ref != "history:bad" for b in profile.session_boosts)
    assert all(c.name != "shouty" for c in profile.channels)


def test_a_disliked_video_is_never_shown():
    for algorithm in ("signals", "signals-videos", "discovery", "subscriptions"):
        kind = "subscription_feed" if algorithm == "subscriptions" else "related"
        source = Source(kind=kind, limit=20)
        videos = [video("d1", "wild", title=f"{FOREST} 8"), video("d2", "wild", title=FOREST)]
        snap = snapshot(
            algorithm,
            history=history(),
            subscriptions=[subscription("wild")],
            dislikes=[disliked("d1", "wild")],
        )
        result = engine.rank(
            RankRequest(snapshot=snap, candidates=[group(source, videos)], trace=True)
        )
        dropped = {d.url[-2:]: d.why for d in result.trace.dropped}
        assert dropped["d1"] == "not_interested", algorithm


def test_each_dislike_pushes_its_creator_further_down():
    videos = [video("v1", "wild", title="Canoe trip"), video("v2", "chef", title="Canoe trip")]
    for algorithm in ("signals", "signals-channels"):
        seen = []
        for count in range(5):
            dislikes = [disliked(f"x{i}", "wild") for i in range(count)]
            found = totals(algorithm, videos, history=history(), dislikes=dislikes)
            seen.append(found["v1"].total)
            assert "disliked" not in found["v2"].factors
        assert seen[0] > seen[1] > seen[2] > seen[3] == seen[4]


def test_a_like_makes_up_for_a_dislike():
    videos = [video("v1", "wild", title="Canoe trip")]
    fields = {"history": history(), "dislikes": [disliked("x1", "wild")]}
    assert "disliked" in totals("signals", videos, **fields)["v1"].factors
    even = totals("signals", videos, favorites=[liked("y1", "wild")], **fields)
    assert "disliked" not in even["v1"].factors


def test_a_video_on_the_subject_of_a_disliked_one_goes_down_a_little():
    videos = [
        video("v1", "new", title="Loud prank compilation 7", views=50_000),
        video("v2", "new", title="Street food noodles Bangkok 9", views=50_000),
    ]
    one = [disliked("x1", "shouty", "Loud prank compilation")]
    for algorithm in ("signals", "signals-videos"):
        found = totals(algorithm, videos, history=history(), dislikes=one)
        assert -0.2 <= found["v1"].factors["disliked"] < 0, algorithm
        assert "disliked" not in found["v2"].factors, algorithm


def test_the_weight_is_a_setting():
    videos = [video("v1", "wild", title="Canoe trip")]
    fields = {"history": history(), "dislikes": [disliked("x1", "wild")]}
    assert totals("signals", videos, {"w_dislike": 0}, **fields)["v1"].factors["disliked"] == 0
    strong = totals("signals", videos, {"w_dislike": 0.9}, **fields)["v1"].factors
    assert strong["disliked"] == -0.3


def test_discovery_puts_a_disliked_creator_last():
    videos = [video(f"a{i}", "wild") for i in range(3)] + [video(f"b{i}", "chef") for i in range(3)]
    snap = snapshot("discovery", {"random_enabled": False}, dislikes=[disliked("x1", "wild")])
    groups = [group(Source(kind="related", video_url="x", limit=20), videos)]
    result = engine.rank(RankRequest(snapshot=snap, candidates=groups))
    assert [v.url[-2:] for row in result.rows for v in row.videos][:3] == ["b0", "b1", "b2"]


def test_dislikes_without_a_creator_or_a_title_only_hide_their_video():
    videos = [video("v1", "wild", title="Canoe trip"), video("v2", "", title="Canoe trip")]
    found = totals("signals", videos, history=history(), dislikes=[disliked("x1"), disliked("x2")])
    assert all("disliked" not in s.factors for s in found.values())


def test_many_disliked_titles_are_read_little_by_little():
    class Cold(HashingEmbedder):
        later: list[str] = []

        def known(self, texts):
            return [False] * len(texts)

        def prefetch(self, texts):
            self.later = texts

    words = ["alpha", "bravo", "cargo", "delta", "eagle", "flint", "gamma", "hotel"]
    many = [
        disliked(f"{a}{b}", title=f"{a} {b} story", at=n)
        for n, (a, b) in enumerate((a, b) for a in words for b in words if a != b)
    ]
    embedder = Cold()
    dislikes = Dislikes(snapshot("signals", dislikes=many))
    dislikes.subjects(embedder.embed(["anything at all"]), embedder)
    assert len(embedder.later) == len(many) - TITLES_NOW
