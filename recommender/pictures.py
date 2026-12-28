"""What Shorts look like, for the memory of what a person likes.

"Wait for it" says nothing of a Short, and three frames of it say a lot. Server sends the frames
once, whoever watches; they are read in the background, side by side as one picture, and only the
vector is kept, under the number Server gives the Short.

The model is loaded with the first frames, so a service that gets none pays nothing for it.
RECOMMENDER_PICTURES=0 leaves pictures out.
"""

import logging
import threading
import time
from collections import OrderedDict, deque
from collections.abc import Callable
from functools import cache
from io import BytesIO
from itertools import pairwise

import numpy as np

from . import settings
from .calibration import calibration_for
from .database import default_database
from .embeddings import MODEL_CACHE, THREADS, PostgresVectorStore, VectorStore, wait_for_pages

REPOSITORY = "onnx-community/siglip2-base-patch32-256-ONNX"
# Four bits: 270 MB in all instead of 730, and as good at telling what was liked.
MODEL_FILE = "onnx/vision_model_q4.onnx"
SIDE = 256
FRAMES = 3
CACHE_SIZE = 8_000
KEPT_DAYS = 60
DAY = 86_400
# Frames that wait take 40 KB a Short; a crowd scrolling faster than they are read does without.
MOST_WAITING = 400
logger = logging.getLogger(__name__)

Read = Callable[[list[bytes]], np.ndarray]


class FrameReader:
    """The vision model, on the processor."""

    def __init__(self):
        import onnxruntime
        from huggingface_hub import hf_hub_download

        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = min(4, THREADS)
        options.inter_op_num_threads = 1
        options.enable_cpu_mem_arena = False
        self._session = onnxruntime.InferenceSession(
            hf_hub_download(REPOSITORY, MODEL_FILE, cache_dir=MODEL_CACHE),
            options,
            providers=["CPUExecutionProvider"],
        )

    def __call__(self, frames: list[bytes]) -> np.ndarray:
        pixels = side_by_side(frames)[None]
        return self._session.run(["pooler_output"], {"pixel_values": pixels})[0][0]


def side_by_side(frames: list[bytes]) -> np.ndarray:
    """The upright middle of each frame, next to each other in one square."""
    from PIL import Image

    edges = [round(SIDE * i / len(frames)) for i in range(len(frames) + 1)]
    strips = []
    for frame, (left, right) in zip(frames, pairwise(edges), strict=True):
        with Image.open(BytesIO(frame), formats=("JPEG",)) as image:
            image.draft("RGB", (SIDE, SIDE))
            width, height = image.size
            half = min(width, round(height * 9 / 16)) // 2
            upright = image.convert("RGB").crop((width // 2 - half, 0, width // 2 + half, height))
        strips.append(np.asarray(upright.resize((right - left, SIDE), Image.Resampling.BICUBIC)))
    return np.concatenate(strips, axis=1).transpose(2, 0, 1).astype(np.float32) / 127.5 - 1


class Pictures:
    def __init__(
        self,
        reader: Callable[[], Read],
        centre: np.ndarray,
        store: VectorStore | None = None,
        name: str = f"{REPOSITORY}/{MODEL_FILE}",
    ):
        self.name = name
        self.size = len(centre)
        self._centre = centre
        self._reader = reader
        self._read: Read | None = None
        self._forget_at = 0.0
        self._store = store
        self._cache: OrderedDict[int, np.ndarray] = OrderedDict()
        self._waiting: deque[tuple[int, list[bytes]]] = deque()
        self._queued: set[int] = set()
        self._lock = threading.Lock()
        self._worker: threading.Thread | None = None

    def vectors(self, keys: list[int]) -> dict[int, np.ndarray]:
        """The unit vectors of the Shorts among these whose pictures were read."""
        with self._lock:
            found = {key: self._cache[key] for key in keys if key in self._cache}
            for key in found:
                self._cache.move_to_end(key)
        missing = [str(key) for key in dict.fromkeys(keys) if key and key not in found]
        if self._store and missing:
            stored = {int(key): v for key, v in self._store.get(missing).items()}
            self._remember(stored)
            found |= stored
        return found

    def coming(self, key: int) -> bool:
        with self._lock:
            return key in self._queued

    def receive(self, shorts: dict[int, list[bytes]]) -> None:
        """Frames to read when no page is being chosen."""
        with self._lock:
            for key, frames in shorts.items():
                room = len(self._waiting) < MOST_WAITING
                if room and frames and key not in self._queued and key not in self._cache:
                    self._queued.add(key)
                    self._waiting.append((key, frames[:FRAMES]))
            if self._waiting and (self._worker is None or not self._worker.is_alive()):
                self._worker = threading.Thread(target=self._drain, daemon=True)
                self._worker.start()

    def _drain(self) -> None:
        while True:
            wait_for_pages()
            with self._lock:
                if not self._waiting:
                    self._worker = None
                    return
                key, frames = self._waiting.popleft()
            try:
                self._keep(key, frames)
            except Exception as error:  # noqa: BLE001 - a Short does without its pictures
                logger.warning("the pictures of a Short were not read: %s", error)
            finally:
                with self._lock:
                    self._queued.discard(key)

    def _keep(self, key: int, frames: list[bytes]) -> None:
        if self._read is None:
            self._read = self._reader()
        raw = self._read(frames)
        # Pictures all share a large part, which says nothing of any of them.
        moved = raw / np.linalg.norm(raw) - self._centre
        new = {key: (moved / max(float(np.linalg.norm(moved)), 1e-6)).astype(np.float32)}
        self._remember(new)
        if self._store:
            self._store.put({str(key): new[key]})
            if time.monotonic() >= self._forget_at:
                self._store.forget(KEPT_DAYS)
                self._forget_at = time.monotonic() + DAY

    def _remember(self, new: dict[int, np.ndarray]) -> None:
        with self._lock:
            self._cache.update(new)
            while len(self._cache) > CACHE_SIZE:
                self._cache.popitem(last=False)


@cache
def default_pictures() -> Pictures | None:
    calibration = calibration_for(REPOSITORY)
    if settings.text("RECOMMENDER_PICTURES", "1") == "0" or calibration is None:
        return None
    database = default_database()
    store = PostgresVectorStore(database, f"{REPOSITORY}/{MODEL_FILE}") if database else None
    return Pictures(FrameReader, calibration.centre.astype(np.float32), store)
