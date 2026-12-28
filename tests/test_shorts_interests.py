"""What someone likes, gathered by meaning and named so that it can be looked for."""

from recommender.shorts_interests import interests
from recommender.shorts_taste import taste_of
from recommender.shorts_wanted import MAX_SUBJECTS, wanted_subjects

from .shorts_factories import SUBJECTS, NoVectors, Subjects, asked, played

MODEL = Subjects(*((name,) for name in SUBJECTS))


def liked(*groups):
    """Viewings of (subject, how many, share played), without the shelf they came from."""
    watches = [w for subject, count, share in groups for w in played(subject, count, share)]
    for watch in watches:
        watch.subject = ""
    return taste_of(asked(watches=watches))


def test_the_widest_interest_comes_first_and_what_is_skipped_does_not():
    taste = liked(("cats", 6, 0.03), ("wood", 3, 1.0), ("chess", 6, 1.0))
    assert interests(taste.viewings, MODEL, 8) == ["chess", "wood"]


def test_an_interest_tired_of_is_not_looked_for():
    others = [(name, 4, 1.0) for name in SUBJECTS[1:]]
    taste = liked(("wood", 3, 1.0), *others, ("wood", 6, 0.03))
    assert sorted(interests(taste.viewings, MODEL, 8)) == sorted(SUBJECTS[1:])


def test_nothing_is_named_before_its_words_have_a_vector():
    taste = liked(("wood", 3, 1.0))
    assert interests(taste.viewings, NoVectors(), 8) == []
    assert interests([], MODEL, 8) == []


def test_this_evening_is_heard_among_the_habits_of_weeks():
    names = "pottery sailing opera karate tennis magic robots castles poker ballet ferrets yoga"
    habits = [(name, 9, 1.0) for name in names.split()]
    evening = [("cats", 13, 0.03), ("chess", 13, 0.03), ("trains", 10, 0.03), ("wood", 4, 1.0)]
    model = Subjects(*((name,) for name, *_ in (*evening, *habits)))
    wanted = wanted_subjects(liked(*habits, *evening), model)
    assert wanted[0] == "wood"
    assert len(wanted) <= MAX_SUBJECTS


def test_the_same_words_are_looked_for_once():
    watches = [*played("wood", 3, 1.0), *played("chess", 3, 1.0)]
    for watch, title in zip(watches, ("oak wood", "wood oak") * 3, strict=True):
        watch.title, watch.subject = title, ""
    wanted = wanted_subjects(taste_of(asked(watches=watches)), MODEL)
    assert len(wanted) == 1
