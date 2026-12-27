"""The route Server calls, in the shape it sends."""

import msgspec
from fastapi.testclient import TestClient

from recommender import main
from recommender.contract_shorts import read_shorts_request

from .shorts_factories import asked, played

client = TestClient(main.app)


def test_the_answer_names_shorts_reasons_and_what_to_fetch():
    body = msgspec.json.encode(asked(watches=played("wood", 6, 1.0), limit=6))
    answer = client.post("/v1/shorts/next", content=body)
    assert answer.status_code == 200
    said = answer.json()
    assert len(said["videos"]) == 6
    assert all(v["url"] and v["reason"]["kind"] for v in said["videos"])
    assert "wood" in said["subjects"]
    assert said["channels"]


def test_a_request_with_nothing_known_is_enough():
    answer = client.post("/v1/shorts/next", json={"now": 0, "candidates": [{"url": "a"}]})
    assert answer.json() == {
        "videos": [{"url": "a", "reason": {"kind": "discovery"}}],
        "subjects": [],
        "channels": [],
    }


def test_an_unreadable_request_is_a_client_error():
    for body in (b"", b"{}", b'{"now": 1, "candidates": [{}]}', b'{"now": 1, "watches": null}'):
        assert client.post("/v1/shorts/next", content=body).status_code == 422


def test_fields_from_a_newer_server_are_left_aside():
    assert read_shorts_request(b'{"now": 1, "tomorrow": true}').now == 1


def test_the_route_is_as_closed_as_the_others(monkeypatch):
    monkeypatch.setattr(main, "TOKEN", "secret")
    assert client.post("/v1/shorts/next", json={"now": 0}).status_code in (401, 403)
