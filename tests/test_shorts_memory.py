"""What is kept of someone's taste for good, and what makes it start anew."""

from base64 import b64decode

import numpy as np
import pytest

from recommender.shorts import next_shorts
from recommender.shorts_memory import WAITED_ENOUGH, WORTH_WRITING, Memory
from recommender.shorts_taste import taste_of

from .shorts_factories import SUBJECTS, NoVectors, Subjects, asked, played, short

MODEL = Subjects(*((name,) for name in SUBJECTS))


def viewings(*watches):
    return taste_of(asked(watches=[watch for some in watches for watch in some])).viewings


def learned(*watches, kept="", model=MODEL):
    memory = Memory(kept, model)
    return memory, memory.learn(viewings(*watches))


LIKES_WOOD = (played("wood", 40, 1.0), played("chess", 40, 0.04, start=300))


def test_it_foretells_what_was_liked_long_after_the_viewings_are_gone():
    _, kept = learned(*LIKES_WOOD)
    later = Memory(kept, MODEL)
    wood, bread, chess = later.foretells([short(s, 1) for s in ("wood", "bread", "chess")])
    assert wood > bread > chess


def test_a_channel_counts_whatever_its_titles():
    films = played("wood", 40, 1.0)
    for watch in films:
        watch.channel_url = "liked"
    memory, _ = learned(films)
    known, other = memory.foretells([short("bread", 1, channel_url=c) for c in ("liked", "b")])
    assert known > other


def test_a_viewing_is_learned_once():
    _, kept = learned(*LIKES_WOOD)
    again = Memory(kept, MODEL)
    before = again.foretells([short(s, 1) for s in SUBJECTS])
    assert again.learn(viewings(*LIKES_WOOD)) == ""
    assert np.array_equal(again.foretells([short(s, 1) for s in SUBJECTS]), before)


def test_it_is_written_again_only_when_it_is_worth_it():
    assert learned(played("wood", WORTH_WRITING - 1, 1.0))[1] == ""
    kept = learned(played("wood", WORTH_WRITING, 1.0))[1]
    assert len(b64decode(kept)) < 4096


class HalfRead(Subjects):
    """A model that has read one title in two."""

    def known(self, texts: list[str]) -> list[bool]:
        return [i % 2 == 0 for i in range(len(texts))]


def test_viewings_the_model_has_not_read_yet_are_waited_for():
    half = HalfRead(*((name,) for name in SUBJECTS))
    assert learned(played("wood", WORTH_WRITING, 1.0), model=half)[1] == ""
    assert learned(played("wood", WAITED_ENOUGH, 1.0), model=half)[1] != ""
    assert learned(played("wood", WAITED_ENOUGH, 1.0), model=NoVectors())[1] == ""


def test_a_memory_made_by_another_title_model_is_left_aside():
    other = Subjects(*((name,) for name in SUBJECTS))
    other.name = "another"
    _, kept = learned(*LIKES_WOOD)
    assert not Memory(kept, other).foretells([short(s, 1) for s in SUBJECTS]).any()
    assert Memory(kept, other).learn(viewings(*LIKES_WOOD)) not in ("", kept)


@pytest.mark.parametrize("kept", ["", "é", "AAAA", "not base 64", "A" * 5000])
def test_a_memory_that_cannot_be_read_starts_anew(kept):
    assert not Memory(kept, MODEL).foretells([short("wood", 1)]).any()


def test_the_answer_carries_it_and_the_next_request_brings_it_back():
    first = next_shorts(asked(watches=played("wood", 40, 1.0)), MODEL)
    assert first.memory
    after = asked(watches=played("wood", 40, 1.0), memory=first.memory)
    assert next_shorts(after, MODEL).memory == ""
