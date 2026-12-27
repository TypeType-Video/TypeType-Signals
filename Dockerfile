FROM python:3.12.16-slim-trixie AS build

COPY --from=ghcr.io/astral-sh/uv:0.13.15 /uv /usr/local/bin/uv
WORKDIR /app
ENV UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
COPY pyproject.toml uv.lock .python-version ./
RUN uv sync --frozen --no-dev --no-install-project --no-cache


FROM python:3.12.16-slim-trixie

RUN groupadd --system --gid 10001 typetype \
    && useradd --system --uid 10001 --gid typetype --home-dir /app --no-create-home typetype \
    && mkdir /models \
    && chown typetype:typetype /models
WORKDIR /app
COPY --from=build /app/.venv ./.venv
COPY recommender ./recommender
COPY LICENSE THIRD_PARTY_NOTICES.md ./

ENV PATH="/app/.venv/bin:$PATH" RECOMMENDER_MODEL_CACHE=/models HF_HOME=/models/huggingface
ENV MALLOC_ARENA_MAX=1 MALLOC_TRIM_THRESHOLD_=65536
# One request, one thread: threads of its own made a page of Shorts wait for its neighbours (57 ms against
# 163 ms late in a visit, 2026-12-27) and saved no time on the largest history.
ENV OPENBLAS_NUM_THREADS=1
ARG APP_VERSION=
ARG REVISION=unknown
ARG BUILD_TIME=unknown
ENV RECOMMENDER_VERSION=$APP_VERSION RECOMMENDER_REVISION=$REVISION RECOMMENDER_BUILD_TIME=$BUILD_TIME
USER typetype
EXPOSE 8190
CMD ["python", "-m", "recommender"]
