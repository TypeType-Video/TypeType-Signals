"""What the home already showed: videos shown often, and above all lately, go further down.

Lower rather than left out: once everything was shown, the page stays full and the videos shown
longest ago come back first.
"""

from .contract import Snapshot

# What being shown takes, all of it from SHOWN_MOST times on. The limit matters: without it a new
# video would open every page until it was shown as often as the others.
SHOWN_WEIGHT = 1.0
SHOWN_MOST = 3
# What being on the last page takes, half as much on the one before, and so on: with every video at
# the limit, this is what makes one page differ from the next.
LATELY_WEIGHT = 1.0


class Shown:
    def __init__(self, snapshot: Snapshot):
        self._weights = {
            video.video_url: SHOWN_WEIGHT * min(video.times, SHOWN_MOST) / SHOWN_MOST
            + LATELY_WEIGHT * 0.5**video.pages_ago
            for video in snapshot.shown
        }

    def weight(self, url: str) -> float:
        return self._weights.get(url, 0.0)

    def factor(self, url: str) -> dict[str, float]:
        """What it takes from the score of a candidate."""
        weight = self.weight(url)
        return {"shown": -weight} if weight else {}
