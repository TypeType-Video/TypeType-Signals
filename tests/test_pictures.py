"""What Shorts look like: how frames are read, kept, and what they teach."""

import threading
from io import BytesIO

import msgspec
import numpy as np
import pytest
from PIL import Image

from recommender import pictures as module
from recommender.contract_shorts import PicturesUpload, ShortPictures, read_pictures_upload
from recommender.pictures import FRAMES, MOST_WAITING, SIDE, Pictures, side_by_side
from recommender.shorts import PICTURES_MOST, next_shorts
from recommender.shorts_memory import Memory
from recommender.shorts_taste import taste_of

from .shorts_factories import SUBJECTS, Subjects, asked, played, shelf, short

MODEL = Subjects(*((name,) for name in SUBJECTS))
COLOURS = {"red": 0, "green": 1, "blue": 2}


def jpeg(colour: str, size=(480, 360)) -> bytes:
    """The upright middle of a Short in a colour, between two black sides."""
    image = Image.new("RGB", size)
    width = size[1] * 9 // 16
    image.paste(Image.new("RGB", (width, size[1]), colour), ((size[0] - width) // 2, 0))
    out = BytesIO()
    image.save(out, "JPEG", quality=95)
    return out.getvalue()


def colours(frames: list[bytes]) -> np.ndarray:
    """A model that sees colours alone."""
    return side_by_side(frames).mean((1, 2)) + 1.5


def seeing(shorts: dict[int, list[bytes]] | None = None, store=None, read=colours) -> Pictures:
    seen = Pictures(lambda: read, np.full(3, 0.5, dtype=np.float32), store, name="colours")
    if shorts:
        seen.receive(shorts)
        rest(seen)
    return seen


def rest(seen: Pictures) -> None:
    worker = seen._worker
    if worker:
        worker.join(5)


def test_the_upright_middles_stand_side_by_side():
    pixels = side_by_side([jpeg("red"), jpeg("lime"), jpeg("blue")])
    assert pixels.shape == (3, SIDE, SIDE)
    for place, channel in ((20, 0), (128, 1), (235, 2)):
        seen = pixels[:, SIDE // 2, place]
        assert seen[channel] > 0.9
        assert np.delete(seen, channel).max() < -0.9


def test_shorts_that_look_alike_have_close_vectors():
    seen = seeing({1: [jpeg("red")] * 3, 2: [jpeg("red")] * 3, 3: [jpeg("blue")] * 3})
    found = seen.vectors([1, 2, 3, 4, 0])
    assert sorted(found) == [1, 2, 3]
    assert np.isclose(np.linalg.norm(found[1]), 1)
    assert found[1] @ found[2] > 0.99 > found[1] @ found[3]


def test_a_picture_that_cannot_be_read_stops_nothing():
    seen = seeing({1: [b"not a picture"] * 3, 2: [], 3: [jpeg("red")] * 3})
    assert list(seen.vectors([1, 2, 3])) == [3]
    assert not seen.coming(1)


def test_a_crowd_does_not_pile_up_pictures():
    gate = threading.Event()

    def slow(frames):
        gate.wait(5)
        return np.ones(3)

    seen = seeing(read=slow)
    seen.receive({key: [b"frame"] * 9 for key in range(1, MOST_WAITING + 100)})
    assert len(seen._waiting) <= MOST_WAITING
    assert all(len(frames) == FRAMES for _, frames in seen._waiting)
    assert seen.coming(2)
    seen._waiting.clear()
    gate.set()
    rest(seen)


class Kept:
    def __init__(self):
        self.vectors: dict[str, np.ndarray] = {}
        self.forgot = 0

    def get(self, texts):
        return {t: self.vectors[t] for t in texts if t in self.vectors}

    def put(self, vectors):
        self.vectors |= vectors

    def forget(self, days):
        self.forgot += 1


def test_a_restart_finds_them_again():
    store = Kept()
    before = seeing({7: [jpeg("green")] * 3}, store).vectors([7])[7]
    assert store.forgot == 1
    assert np.array_equal(seeing(store=store).vectors([7])[7], before)


def watched(colour_of) -> tuple[list, Pictures]:
    """Titles that say nothing: only the pictures tell the liked ones from the skipped."""
    watches = [*played("same", 20, 1.0), *played("same", 20, 0.04, start=300)]
    for key, watch in enumerate(watches, 1):
        watch.title, watch.key = "wait for it", key
    return watches, seeing({w.key: [jpeg(colour_of(w))] * 3 for w in watches})


def test_the_memory_learns_what_liked_shorts_look_like():
    watches, seen = watched(lambda w: "red" if w.watched_s > 10 else "blue")
    seen.receive({100: [jpeg("red")] * 3, 101: [jpeg("blue")] * 3})
    rest(seen)
    alike = [short("same", n, key=100 + n, title="wait for it") for n in range(3)]
    kept = Memory("", MODEL, seen).learn(taste_of(asked(watches=watches)).viewings)
    red, blue, unseen = Memory(kept, MODEL, seen).foretells(alike)
    assert red > unseen > blue
    assert not Memory(kept, MODEL).foretells(alike).any()


def test_an_answer_asks_for_what_was_not_seen():
    candidates = [msgspec.structs.replace(s, key=n) for n, s in enumerate(shelf(), 1)]
    first = next_shorts(asked(candidates=candidates, limit=5), MODEL, seeing())
    assert first.pictures[:5] == [video.url for video in first.videos]
    assert len(first.pictures) == PICTURES_MOST
    known = {s.key: [jpeg("red")] * 3 for s in candidates if s.url in first.pictures}
    again = next_shorts(asked(candidates=candidates, limit=5), MODEL, seeing(known))
    assert not set(again.pictures) & set(first.pictures)
    assert next_shorts(asked(candidates=candidates), MODEL).pictures == []
    assert next_shorts(asked(), MODEL, seeing()).pictures == []


def test_frames_arrive_as_they_were_sent():
    sent = PicturesUpload(shorts=[ShortPictures(key=4_000_000_000, frames=[jpeg("red")])])
    assert read_pictures_upload(msgspec.json.encode(sent)) == sent
    with pytest.raises(msgspec.MsgspecError):
        read_pictures_upload(b'{"shorts":[{"frames":[]}]}')


def test_pictures_can_be_turned_off(monkeypatch):
    monkeypatch.setenv("RECOMMENDER_PICTURES", "0")
    module.default_pictures.cache_clear()
    assert module.default_pictures() is None
    module.default_pictures.cache_clear()
