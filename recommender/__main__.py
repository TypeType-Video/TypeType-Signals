"""Starts the service: `python -m recommender`. Address and port come from the environment."""

import logging

import uvicorn

from .settings import text, whole


def workers() -> int:
    """One process answers one page of Shorts at a time: a crowd needs several. They hand each
    other histories and plans through the shared cache, so without one there is only one."""
    asked = max(1, whole("RECOMMENDER_WORKERS", 1))
    if asked > 1 and not text("RECOMMENDER_CACHE_URL"):
        logging.getLogger("recommender").warning(
            "RECOMMENDER_WORKERS=%d needs RECOMMENDER_CACHE_URL: one worker started", asked
        )
        return 1
    return asked


if __name__ == "__main__":
    uvicorn.run(
        "recommender.main:app",
        host=text("RECOMMENDER_HOST", "0.0.0.0"),
        port=whole("RECOMMENDER_PORT", 8190),
        workers=workers(),
    )
