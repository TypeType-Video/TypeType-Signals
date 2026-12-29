"""A person who hides music: nothing on their page starts from the music they watched.

The Server tells which watched videos are music. Such a video is no seed, and neither is a
subject or a channel made mostly of them: the page asks for the person's other interests
instead, so it stays as full.
"""

from ..contract import HistoryItem, Snapshot
from ..signals_profile import Group

MOSTLY = 0.5
# A watch counts as an interest to start from once half of it was seen.
WATCHED = 0.5


class Quiet:
    def __init__(self, snapshot: Snapshot):
        self.urls: set[str] = set()
        self.ids: set[str] = set()
        self._channels: dict[str, list[int]] = {}
        if not snapshot.overrides.hide_music:
            return
        for item in snapshot.history:
            watched = self._channels.setdefault(item.channel_url, [0, 0])
            watched[0] += 1
            watched[1] += item.music
            if item.music:
                self.urls.add(item.video_url)
                self.ids.add(item.id)

    def video(self, url: str | None) -> bool:
        return url in self.urls

    def group(self, group: Group) -> bool:
        music = sum(1 for member in group.members if member in self.ids)
        return music > 0 and music >= MOSTLY * len(group.members)

    def instead(self, snapshot: Snapshot, asked: set[str], room: int) -> list[HistoryItem]:
        """The newest other watches, which take the turns of the music left out."""
        if not self.urls or room <= 0:
            return []
        others: dict[str, HistoryItem] = {}
        for item in sorted(snapshot.history, key=lambda h: -h.watched_at):
            if item.music or item.video_url in asked or item.is_short:
                continue
            if (item.watched_share or 0) >= WATCHED:
                others.setdefault(item.video_url, item)
        return list(others.values())[:room]

    def channel(self, url: str) -> bool:
        watched, music = self._channels.get(url, (0, 0))
        return music > 0 and music >= MOSTLY * watched
