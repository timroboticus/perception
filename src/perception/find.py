"""Drives a small robot to an object that a detector knows by name. Nothing here is learned."""

from collections import deque
from collections.abc import Mapping
from concurrent.futures import Future, ThreadPoolExecutor

import numpy as np

from perception.detector import Array, Detection, Detector, Seen


def overlap(a: Detection, b: Detection) -> float:
    """Shared part of the area that two boxes cover together."""
    sides = [max(0.0, min(a.box[i + 2], b.box[i + 2]) - max(a.box[i], b.box[i])) for i in range(2)]
    areas = [(d.box[2] - d.box[0]) * (d.box[3] - d.box[1]) for d in (a, b)]
    shared = sides[0] * sides[1]
    return shared / max(sum(areas) - shared, 1e-9)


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
        """A new result and the time its picture was taken, if there is one.

        `observation` is that of `robots_gym.ObjectTask` for one robot. Call it after every step:
        it needs `image`, `picture`, `picture_s`, `looking_at` and `seen`."""
        if len(observation["seen"]) != 1:
            raise ValueError(
                f"this serves one robot, but got observations of {len(observation['seen'])}: "
                "make one for each, and give it only that robot's rows, as in rows[i : i + 1]"
            )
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

    Where the box around an object ends at the floor tells how far away it is, so the robot knows
    its place and can drive around something to get there.

    Call it with a batch of one observation and whether it is the first of an episode.
    """

    STOP_M = 0.33
    """From the robot's middle to the nearest edge of the object."""
    CLEAR_M = 0.32
    SEARCH_TURN = 0.45
    SPEED = 0.6
    FORGET_S = 15.0
    """How long to go on toward something that is no longer seen."""
    FAR_M = 3.0

    def __init__(
        self,
        detector: Detector,
        name: str,
        view_deg: float = 102.0,
        camera_height_m: float = 0.05,
        camera_ahead_m: float = 0.09,
    ) -> None:
        """`view_deg` is the camera's horizontal angle of view. The camera looks straight ahead,
        `camera_ahead_m` in front of the robot's middle."""
        if name not in detector.names:
            raise ValueError(f"{detector.name} doesn't know `{name}`, only {detector.names}")
        self.name = name
        self.eyes = Eyes(detector)
        self._half_width = np.tan(np.radians(view_deg) / 2)
        self._height = camera_height_m
        self._ahead = camera_ahead_m
        self._restart()

    def _restart(self) -> None:
        self.eyes.reset()
        self._shown: Seen | None = None
        self.state = "search"
        self._poses: deque[tuple[float, float, float, float]] = deque(maxlen=60)
        self._place: Array | None = None
        self._sure = 0.0
        self._seen_s = -np.inf
        self._turned = 0.0
        self._heading: float | None = None
        self._open: list[tuple[float, float]] = []
        self._searched: list[Array] = []
        self._way = 0.0
        self._until = 0.0
        self._away = 1.0
        self._detours = 0
        self._avoided_s = -np.inf
        self._light = False

    def _notice(self, seen: Seen, taken_s: float) -> None:
        picture = self.eyes.last_picture
        assert picture is not None
        # Its own light makes pictures brighter, so it stays on once it was needed.
        self._light |= float(picture.mean()) < 30
        # The robot has moved since the picture was taken.
        times, *pose = zip(*self._poses, strict=True)
        x, z, heading = (float(np.interp(taken_s, times, values)) for values in pose)
        here = np.array([x, z])
        found = self._found(seen)
        if found is None:
            if self._place is not None:
                way, distance = self._to(self._place, here)
                # In plain view, but the detector no longer agrees.
                if abs(_wrap(way - heading)) < 0.6 and distance > 0.5:
                    self._sure = max(self._sure - 0.2, 0.0)
            return
        across = (2 * found.center[0] - 1) * self._half_width
        down = (2 * found.box[3] - 1) * self._half_width * picture.shape[0] / picture.shape[1]
        depth = float(np.clip(self._height / max(down, 1e-3), 0.05, self.FAR_M))
        ahead, left = depth + self._ahead, -across * depth
        sin, cos = np.sin(heading), np.cos(heading)
        place = np.array([x - sin * ahead - cos * left, z - cos * ahead + sin * left])
        way = self._to(place, here)[0]
        if self._place is None or abs(_wrap(way - self._to(self._place, here)[0])) > 0.4:
            # Something else, or the first sight of it. What was surer before is kept.
            if found.score <= self._sure and taken_s - self._seen_s < 3.0:
                return
            self._place, self._sure = place, found.score
        else:
            self._place = 0.5 * (self._place + place)
            self._sure = min(self._sure + found.score, 5.0)
        self._seen_s = taken_s

    def _found(self, seen: Seen) -> Detection | None:
        """The best sighting, without weak ones and those that look more like something else."""
        likely = [d for d in seen.detections if d.score > 0.4 and not self._is_floor(d)]
        likely.sort(key=lambda d: -d.score)
        for i, found in enumerate(likely):
            if found.name == self.name and all(overlap(found, d) < 0.6 for d in likely[:i]):
                return found
        return None

    @staticmethod
    def _is_floor(found: Detection) -> bool:
        """Detectors take the floor, seen from this low, for a bed or a table."""
        left, top, right, bottom = found.box
        return top > 0.4 and bottom > 0.95 and right - left > 0.8

    @staticmethod
    def _to(place: Array, here: Array) -> tuple[float, float]:
        """Heading and distance."""
        x, z = place - here
        return float(np.arctan2(-x, -z)), float(np.hypot(x, z))

    def __call__(self, observation: Mapping[str, Array], first: bool) -> Array:
        if first:
            self._restart()
        time_s = float(observation["time_s"][0, 0])
        x, z, heading = (float(v) for v in observation["odometry"][0])
        last = heading if self._heading is None else self._heading
        # Never jumps by a full turn, so that it can be interpolated.
        self._heading = last + _wrap(heading - last)
        self._turned += self._heading - last
        self._poses.append((time_s, x, z, self._heading))
        result = self.eyes.look(observation)
        if result is not None:
            self._notice(*result)
        front, left, right = (float(r) for r in observation["ranges_m"][0])
        throttle, left_turn = self._decide(time_s, np.array([x, z]), front, left, right)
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

    def _toward(self, heading: float) -> tuple[float, float]:
        assert self._heading is not None
        error = _wrap(heading - self._heading)
        ahead = max(0.0, float(np.cos(error))) ** 2
        return self.SPEED * ahead, float(np.clip(1.2 * error, -0.6, 0.6))

    def _decide(
        self, time_s: float, here: Array, front: float, left: float, right: float
    ) -> tuple[float, float]:
        """Throttle, and how hard to turn left. The robot's own steer is positive to the right."""
        assert self._heading is not None
        if self.state == "arrived":
            return 0.0, 0.0
        known = self._place is not None and self._sure >= 1.5
        known &= time_s - self._seen_s < self.FORGET_S
        way, distance = 0.0, np.inf
        if known and self._place is not None:
            way, distance = self._to(self._place, here)
            facing = abs(_wrap(way - self._heading)) < 0.4
            lately = time_s - self._seen_s < 3.0
            touching = front + self._ahead < self.STOP_M and distance < self.STOP_M + 0.3
            if facing and lately and touching:
                self.state = "arrived"
                return 0.0, 0.0
            if distance < 0.15:
                # It isn't where it was thought to be.
                self._place, known = None, False

        # What is in front of the target is in the way; the target itself isn't.
        near = known and distance < front + self._ahead + 0.3
        if self.state == "avoid":
            if min(left, right) > self.CLEAR_M and front > 1.2 * self.CLEAR_M:
                self.state, self._way = "pass", self._heading
                self._until = time_s + min(1.0 + 0.6 * self._detours, 4.0)
            return 0.0, self._away * self.SEARCH_TURN
        blocked = min(left, right) < 0.6 * self.CLEAR_M or front < self.CLEAR_M
        if self.state != "search" and blocked and not near:
            # Around a large thing it keeps to one side, and goes farther each time.
            if time_s - self._avoided_s > 8.0:
                self._away, self._detours = 1.0 if left > right else -1.0, 0
            self.state, self._avoided_s = "avoid", time_s
            self._detours += 1
            return 0.0, self._away * self.SEARCH_TURN
        if self.state == "pass" and time_s < self._until:
            return self._toward(self._way)
        if known:
            self.state = "approach"
            throttle, turn = self._toward(way)
            return throttle * float(np.clip(distance - self.STOP_M + 0.4, 0.4, 1.0)), turn
        if self.state == "explore" and time_s < self._until:
            return self._toward(self._way)
        if self.state != "search":
            self.state, self._turned, self._open = "search", 0.0, []
        self._open.append((min(front, 2.0), self._heading))
        if abs(self._turned) > 2 * np.pi:
            self._searched.append(here)
            self.state, self._way = "explore", self._freest(here)
            self._until = time_s + 5.0
        return 0.0, self.SEARCH_TURN

    def _freest(self, here: Array) -> float:
        """A direction with room ahead, away from where it has looked around already."""

        def worth(view: tuple[float, float]) -> float:
            room, heading = view
            there = here - room * np.array([np.sin(heading), np.cos(heading)])
            return room + min(float(np.hypot(*(there - s))) for s in self._searched)

        return max(self._open, key=worth)[1]
