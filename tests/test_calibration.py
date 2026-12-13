import numpy as np
import pytest

from recommender.calibration import Calibration, calibration_for
from recommender.remote_embeddings import EmbeddingError, RemoteEmbedder

HARRIER = "microsoft/harrier-oss-v1-0.6b"


def _answer(vectors):
    return {"data": [{"index": i, "embedding": list(v)} for i, v in enumerate(vectors)]}


def test_titles_that_all_look_alike_are_told_apart():
    rng = np.random.default_rng(1)
    centre = np.zeros(64)
    centre[0] = 5.0
    vectors = centre + rng.normal(size=(300, 64)) * 0.4
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    assert (vectors @ vectors.T).mean() > 0.6
    read = Calibration("", 0.26, vectors.mean(0)).apply(vectors)
    assert np.allclose(np.linalg.norm(read, axis=1), 1.0)
    unrelated = (read @ read.T)[~np.eye(len(read), dtype=bool)]
    assert unrelated.mean() == pytest.approx(0.26, abs=0.02)


def test_harrier_gets_its_prompt_and_its_scale():
    sent = []

    def post(body):
        sent.extend(body["input"])
        return _answer(np.eye(1024)[: len(body["input"])])

    embedder = RemoteEmbedder("http://models.local/v1", HARRIER, post=post)
    vectors = embedder.embed(["Camping", "Street food"])
    assert sent[0].startswith("Instruct: ") and sent[0].endswith("\nQuery: camping")
    assert vectors.shape == (2, 1025)
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0)


def test_another_model_is_left_as_it_is():
    assert calibration_for("tiny") is None


def test_a_wrong_model_under_that_name_is_refused():
    embedder = RemoteEmbedder(
        "http://models.local/v1", HARRIER, post=lambda _: _answer([[1.0, 0.0]])
    )
    with pytest.raises(EmbeddingError, match="gives 2 numbers per title, not 1024"):
        embedder.embed(["camping"])
