"""What a served model needs for its closeness to read like the local model's.

Every threshold was measured on the local model, where two unrelated titles are about 0.2 apart
in cosine. Some models put every title close to every other (0.73 for harrier 0.6B), and all the
titles would join one interest. Taking out the centre shared by all titles, then giving back a
fixed `shared` part, brings the scale back: 0.55 there is then as rare as 0.55 here.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

FOLDER = Path(__file__).parent / "calibrations"


@dataclass(frozen=True)
class Calibration:
    prompt: str
    shared: float
    centre: np.ndarray

    def apply(self, vectors: np.ndarray) -> np.ndarray:
        """Unit vectors, one dimension longer: the last one carries the shared part."""
        moved = vectors - self.centre
        norms = np.linalg.norm(moved, axis=1, keepdims=True)
        moved = moved / np.where(norms == 0, 1, norms) * np.sqrt(1 - self.shared)
        return np.hstack([moved, np.full((len(moved), 1), np.sqrt(self.shared))])


def calibration_for(model: str) -> Calibration | None:
    for path in FOLDER.glob("*.json"):
        data = json.loads(path.read_text())
        if data["model"].lower() == model.lower():
            return Calibration(data["prompt"], data["shared"], np.array(data["centre"]))
    return None
