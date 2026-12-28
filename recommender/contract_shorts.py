"""What Server sends to choose the next Shorts, and what it gets back (`/v1/shorts/next`).

One round trip, and nothing is remembered here in between: everything the choice needs is in the
request, `memory` included, so a restart in the middle of a visit changes nothing. The answer has
two halves: the Shorts to play now, taken only from the candidates, and what Server should fetch
for the request after this one. Nobody waits for YouTube while scrolling.

These are msgspec records, not models: a request carries hundreds of them and is read while
someone is scrolling.
"""

from typing import Literal

import msgspec


class ShortWatch(msgspec.Struct, kw_only=True, gc=False):
    """What became of one Short: `watched_s` counts every loop."""

    title: str = ""
    channel_url: str = ""
    # The subject Server fetched it under, when it knows.
    subject: str = ""
    duration_s: float = 0
    watched_s: float = 0
    refused: bool = False
    at: int = 0
    # The number Server gives a Short, the same wherever it comes. 0 when it gives none.
    key: int = 0


class FinishedVideo(msgspec.Struct, kw_only=True, gc=False):
    """An ordinary video watched to the end: a first idea of someone new to Shorts."""

    title: str = ""
    channel_url: str = ""


class Short(msgspec.Struct, kw_only=True, gc=False):
    """A Short that may come next, or one already given."""

    url: str
    key: int = 0
    title: str = ""
    channel_url: str = ""
    subject: str = ""
    # What the place where Server found it says of it already, from 0 to 1.
    gain: float = 0
    views: int = 0
    uploaded: int = 0
    # From a channel the person subscribes to.
    followed: bool = False


class ShortsRequest(msgspec.Struct, kw_only=True):
    now: int
    # The same seed and the same request give the same answer.
    seed: int = 0
    limit: int = 10
    # Oldest first.
    watches: list[ShortWatch] = []
    finished: list[FinishedVideo] = []
    # The last Shorts given, played or not, the newest last.
    recent: list[Short] = []
    candidates: list[Short] = []
    # Subjects the person added in their own words, and titles of the subjects they hid.
    interests: list[str] = []
    hidden: list[str] = []
    # Channels liked before the first of these viewings.
    channels: list[str] = []
    # What an earlier answer said to keep, as it was.
    memory: str = ""


ReasonKind = Literal["taste", "subject", "channel", "followed", "discovery"]


class ShortReason(msgspec.Struct, kw_only=True, omit_defaults=True):
    """Why a Short was chosen. `about` is the title, subject or channel that brought it."""

    kind: ReasonKind
    about: str = ""


class PickedShort(msgspec.Struct, kw_only=True):
    url: str
    reason: ShortReason


class ShortsAnswer(msgspec.Struct, kw_only=True, omit_defaults=True):
    videos: list[PickedShort]
    # What to fetch for the next request, the most useful first.
    subjects: list[str]
    channels: list[str]
    # What Server keeps for this person and sends with the next requests. Without it, nothing to
    # change.
    memory: str = ""
    # Shorts whose pictures would help the next choices, the most useful first.
    pictures: list[str] = []


class ShortPictures(msgspec.Struct, kw_only=True):
    """Three frames of a Short in the order they come, as JPEG."""

    key: int
    frames: list[bytes]


class PicturesUpload(msgspec.Struct, kw_only=True):
    shorts: list[ShortPictures]


_read = msgspec.json.Decoder(ShortsRequest, strict=False)
_read_pictures = msgspec.json.Decoder(PicturesUpload)


def read_shorts_request(raw: bytes) -> ShortsRequest:
    """The request a body of JSON holds; raises msgspec.MsgspecError when it does not."""
    return _read.decode(raw)


def read_pictures_upload(raw: bytes) -> PicturesUpload:
    """The frames of `/v1/shorts/pictures`; raises msgspec.MsgspecError like the request."""
    return _read_pictures.decode(raw)
