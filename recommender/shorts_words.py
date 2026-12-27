"""What a word of a liked title is worth by itself.

"Farming" in "Aura farming" has nothing to do with farms: taken alone, it brought tractors to
someone who had watched a meme (2026-12-27). A word counts for what its own meaning shares with
the titles that carried it: 0.71 for "aura" there, 0.39 for "farming".
"""

import numpy as np

from .embeddings import Embedder
from .shorts_meaning import ready
from .shorts_taste import Taste, title_words

NOTHING = 0.4
ALL = 0.6
MOST = 200


def senses(names: set[str], taste: Taste, embedder: Embedder) -> dict[str, float]:
    """From 0 to 1 for each of these liked words; one not in the answer has no vector yet."""
    carried: dict[str, list[int]] = {}
    for i, (title, weight) in enumerate(zip(taste.titles, taste.weights, strict=True)):
        if weight > 0:
            for word in title_words(title):
                if word in names and taste.words.get(word, 0) > 0:
                    carried.setdefault(word, []).append(i)
    asked = sorted(carried, key=lambda word: (-taste.words[word], word))[:MOST]
    known = [asked[i] for i in ready(asked, embedder)]
    titles = sorted({i for word in known for i in carried[word]})
    there = [titles[i] for i in ready([taste.titles[i] for i in titles], embedder)]
    if not known or not there:
        return {}
    row = {title: i for i, title in enumerate(there)}
    close = embedder.embed(known) @ embedder.embed([taste.titles[i] for i in there]).T
    told = {}
    for word, likeness in zip(known, close, strict=True):
        if rows := [row[i] for i in carried[word] if i in row]:
            told[word] = float(np.clip((likeness[rows].mean() - NOTHING) / (ALL - NOTHING), 0, 1))
    return told
