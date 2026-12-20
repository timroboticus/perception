"""Sends a humanoid to an object that a detector knows by name. It walks there by itself."""

from collections import deque
from collections.abc import Mapping

import numpy as np

from perception.detector import Array, Detection, Detector
from perception.find import Eyes


class GoTo:
    """For `robots_gym.HUMANOID`: looks for `name` in its pictures, measures how far away it is with
    the depth camera, and tells the robot. Until then it looks around by itself.

    Call it with the signals of one robot after every step; it returns the action.
    """

    SURE = 0.4
    """Score from which it believes the detector."""
    FAR_M = 3.0
    """For what the depth camera can't reach: it goes closer and looks again."""

    def __init__(
        self,
        detector: Detector,
        name: str,
        view_deg: tuple[float, float] = (69.4, 42.5),
        depth_view_deg: tuple[float, float] = (87.0, 58.0),
        depth_px: tuple[int, int] = (32, 18),
    ) -> None:
        if name not in detector.names:
            raise ValueError(f"{detector.name} doesn't know `{name}`, only {detector.names}")
        self.name = name
        self.eyes = Eyes(detector)
        self._half = np.tan(np.radians(view_deg) / 2)
        sides = [
            ((2 * np.arange(n) + 1) / n - 1) * np.tan(np.radians(deg) / 2)
            for n, deg in zip(depth_px, depth_view_deg, strict=True)
        ]
        x, y = np.meshgrid(*sides)
        self._rays = np.stack([x.ravel(), y.ravel()], 1)
        self.reset()

    def reset(self) -> None:
        self.eyes.reset()
        self.place: tuple[float, float] | None = None
        """Where it last saw it: radians to the right and metres."""
        self._before: deque[tuple[float, Array, Array]] = deque(maxlen=40)
        self._in_a_row = 0

    def __call__(self, signals: Mapping[str, Array]) -> Array:
        now = float(signals["time_s"][0, 0])
        head = signals["joint_angles_rad"][0, -2:].copy()
        self._before.append((now, head, signals["depth_m"][0].copy()))
        action = np.zeros((1, 6), np.float32)
        action[0, 3] = -1.0
        result = self.eyes.look({**signals, "image": signals["images"]})
        if result is not None:
            seen, taken_s = result
            found = seen.best(self.name)
            sure = found is not None and found.score >= self.SURE
            self._in_a_row = self._in_a_row + 1 if sure else 0
            # One glimpse is often a mistake.
            if found is not None and self._in_a_row > 1:
                right, far = self.place = self._where(found, taken_s)
                action[0, :3] = right / np.pi, far / 5, now - taken_s
        return action

    def _where(self, found: Detection, taken_s: float) -> tuple[float, float]:
        _, (pan, tilt), depth = min(self._before, key=lambda b: abs(b[0] - taken_s))
        left, top, right, bottom = (
            (2 * share - 1) * self._half[i % 2] for i, share in enumerate(found.box)
        )
        middle = np.array([(left + right) / 2, (top + bottom) / 2])
        # The edges of the box show what is behind it.
        inner = np.abs(self._rays - middle) < 0.3 * np.array([right - left, bottom - top])
        inside = inner.all(1)
        inside[np.argmin(np.square(self._rays - middle).sum(1))] = True
        distances = depth[inside][np.isfinite(depth[inside])]
        away = float(np.percentile(distances, 30)) if distances.size else self.FAR_M
        ahead = away * (np.cos(tilt) + middle[1] * np.sin(tilt))
        side = away * middle[0]
        # Positive angles turn the head left.
        return float(np.arctan2(side, ahead) - pan), float(np.hypot(side, ahead))
