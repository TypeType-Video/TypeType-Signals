"""How many processes answer."""

import pytest

from recommender.__main__ import workers


@pytest.mark.parametrize(
    ("asked", "cache", "started"),
    [
        ("", "", 1),
        ("0", "redis://cache:6379", 1),
        ("3", "redis://cache:6379", 3),
        # Without a shared cache, one process would not know the history another received.
        ("3", "", 1),
    ],
)
def test_several_processes_need_a_shared_cache(monkeypatch, asked, cache, started):
    monkeypatch.setenv("RECOMMENDER_WORKERS", asked)
    monkeypatch.setenv("RECOMMENDER_CACHE_URL", cache)
    assert workers() == started
