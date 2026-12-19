"""Drives a small robot to an object that a detector knows by name. Nothing here is learned."""

from collections import deque
from collections.abc import Mapping
from concurrent.futures import Future, ThreadPoolExecutor

import numpy as np

from perception.detector import Array, Detector, Seen


def _wrap(angle: float) -> float:
    return (angle + np.pi) % (2 * np.pi) - np.pi


class Eyes:
    """Runs a detector on the pictures that the robot's computer gets to, and hands over each result
    when that computer would have had it.

    The detector works in a thread, so a simulation goes on meanwhile. It only waits if this
    computer is slower than the simulated one.
    """

    def __init__(self, detector: Detector) -> None:
        self.detector = detector
        self._thread = ThreadPoolExecutor(1)
        self.reset()

    def reset(self) -> None:
        self._pictures: dict[int, tuple[Array, float]] = {}
        self._running: dict[int, Future[Seen]] = {}
        self.last: Seen | None = None
        self.last_picture: Array | None = None
        self._done = 0

    def _start(self, number: int) -> None:
        if number in self._pictures and number not in self._running:
            picture = self._pictures[number][0]
            self._running[number] = self._thread.submit(self.detector.detect, picture)

    def look(self, observation: Mapping[str, Array]) -> tuple[Seen, float] | None:
        """A new result and the time its picture was taken, if there is one."""
        newest, busy, seen = (
            int(observation[name][0, 0]) for name in ("picture", "looking_at", "seen")
        )
        if newest and newest not in self._pictures:
            self._pictures[newest] = (observation["image"][0], observation["picture_s"][0, 0])
        self._start(busy)
        if seen <= self._done or seen not in self._pictures:
            return None
        self._start(seen)
        self._done = seen
        self.last = self._running[seen].result()
        self.last_picture, taken_s = self._pictures[seen]
        for old in [n for n in self._pictures if n <= seen]:
            del self._pictures[old]
            self._running.pop(old, None)
        return self.last, float(taken_s)


class FindObject:
    """Turns until the detector sees `name`, drives up to it and stops, keeping clear of what the
    distance sensors notice. For robots like `robots_gym.ROVER_VISION`, with `ObjectTask`.

    Call it with a batch of one observation and whether it is the first of an episode.
    """

    STOP_M = 0.25
    CLEAR_M = 0.32
    SEARCH_TURN = 0.45
    SPEED = 0.6
    FORGET_S = 4.0
    """How long to go on toward something that is no longer seen."""

    def __init__(self, detector: Detector, name: str, view_deg: float = 102.0) -> None:
        """`view_deg` is the camera's horizontal angle of view."""
        if name not in detector.names:
            raise ValueError(f"{detector.name} doesn't know `{name}`, only {detector.names}")
        self.name = name
        self.eyes = Eyes(detector)
        self._half_width = np.tan(np.radians(view_deg) / 2)
        self._restart()

    def _restart(self) -> None:
        self.eyes.reset()
        self._shown: Seen | None = None
        self.state = "search"
        self._heading = 0.0
        self._headings: deque[tuple[float, float]] = deque(maxlen=60)
        self._time: float | None = None
        self._target: float | None = None
        self._sightings = 0
        self._seen_s = -np.inf
        self._size = 0.0
        self._turned = 0.0
        self._open = (0.0, 0.0)
        self._until = 0.0
        self._away = 1.0
        self._light = False

    def _heading_at(self, time_s: float) -> float:
        times, headings = zip(*self._headings, strict=True)
        return float(np.interp(time_s, times, headings))

    def _notice(self, seen: Seen, taken_s: float) -> None:
        # Its own light makes pictures brighter, so it stays on once it was needed.
        picture = self.eyes.last_picture
        self._light |= picture is not None and float(picture.mean()) < 30
        found = seen.best(self.name)
        if found is None:
            return
        # The robot has turned since the picture was taken.
        across = (2 * found.center[0] - 1) * self._half_width
        target = self._heading_at(taken_s) - float(np.arctan(across))
        same = self._target is not None and abs(_wrap(target - self._target)) < 0.4
        self._sightings = self._sightings + 1 if same else 1
        self._target = target
        self._seen_s = taken_s
        self._size = found.box[2] - found.box[0]

    def __call__(self, observation: Mapping[str, Array], first: bool) -> Array:
        if first:
            self._restart()
        time_s = float(observation["time_s"][0, 0])
        dt = 0.0 if self._time is None else time_s - self._time
        turn = float(observation["gyro_rad_s"][0, 1]) * dt
        self._time = time_s
        self._heading += turn
        self._headings.append((time_s, self._heading))
        result = self.eyes.look(observation)
        if result is not None:
            self._notice(*result)
        front, left, right = (float(r) for r in observation["ranges_m"][0])
        throttle, left_turn = self._decide(time_s, turn, front, left, right)
        return np.array([[throttle, -left_turn, 1.0 if self._light else -1.0]], np.float32)

    def panels(self) -> list[tuple] | None:
        """For `robots_gym.view`: what the detector saw last, and exactly what it was given."""
        seen, picture = self.eyes.last, self.eyes.last_picture
        if seen is None or picture is None or seen is self._shown:
            return None
        self._shown = seen
        marks = [(*d.box, f"{d.name} {d.score:.0%}", d.name == self.name) for d in seen.detections]
        model = self.eyes.detector.name
        return [
            (f"{model} sees ({self.state}: {self.name})", picture, marks),
            ("Exactly what the model was given", seen.model_input, []),
        ]

    def _decide(
        self, time_s: float, turn: float, front: float, left: float, right: float
    ) -> tuple[float, float]:
        """Throttle, and how hard to turn left. The robot's own steer is positive to the right."""
        known = self._sightings >= 2 and time_s - self._seen_s < self.FORGET_S
        error = _wrap(self._target - self._heading) if known and self._target is not None else 0.0
        if self.state == "arrived":
            return 0.0, 0.0
        if known and abs(error) < 0.35 and front < self.STOP_M:
            self.state = "arrived"
            return 0.0, 0.0
        if self.state == "avoid":
            if min(left, right) > self.CLEAR_M and front > 1.2 * self.CLEAR_M:
                self.state, self._until = "pass", time_s + 1.0
            return 0.0, self._away * self.SEARCH_TURN
        # What is in front of the target is in the way; the target itself isn't.
        close = known and abs(error) < 0.35 and self._size > 0.25
        blocked = min(left, right) < 0.6 * self.CLEAR_M or (front < self.CLEAR_M and not close)
        if self.state != "search" and blocked:
            self.state, self._away = "avoid", 1.0 if left > right else -1.0
            return 0.0, self._away * self.SEARCH_TURN
        if self.state == "pass" and time_s < self._until:
            return self.SPEED, 0.0
        if known:
            self.state = "approach"
            ahead = max(0.0, np.cos(error)) ** 2
            slow = float(np.clip((front - self.STOP_M) / 0.4, 0.4, 1.0)) if close else 1.0
            return self.SPEED * ahead * slow, float(np.clip(1.2 * error, -0.6, 0.6))
        if self.state == "explore" and time_s < self._until:
            error = _wrap(self._open[1] - self._heading)
            return self.SPEED * max(0.0, np.cos(error)) ** 2, float(np.clip(error, -0.6, 0.6))
        if self.state != "search":
            self.state, self._turned, self._open = "search", 0.0, (0.0, self._heading)
        self._turned += turn
        room = min(front, 2.0)
        if room > self._open[0]:
            self._open = (room, self._heading)
        if abs(self._turned) > 2 * np.pi:
            self.state, self._until = "explore", time_s + 5.0
        return 0.0, self.SEARCH_TURN
