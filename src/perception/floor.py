"""Where on the floor the things are that a detector sees, from a camera at a known place."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from perception.detector import Array, Detection, Detector, Seen, without_duplicates
from perception.find import Eyes

EDGE = 0.005
"""Share of a picture: a box this close to its edge may only have a part of the thing."""

SHADOW = 0.06
"""Share of a box's height, as measured with YOLO26n for a ball, an apple and cups."""


class Lens:
    """Which way a point of the picture looks: forward is -z, x to the right and y up.

    A wide lens bends straight lines. `view_deg` are its published horizontal, vertical and diagonal
    angles of view, which a polynomial through them and the focal length meets.
    """

    def __init__(
        self, focal_mm: float, sensor_mm: tuple[float, float], view_deg: tuple[float, float, float]
    ) -> None:
        self._half = np.array(sensor_mm) / 2
        wide, high = self._half
        radii = np.array([wide, high, np.hypot(wide, high)])
        rest = np.radians(view_deg) / 2 - radii / focal_mm
        powers = np.array([3, 5, 7])
        self._bends = np.array([1 / focal_mm, *np.linalg.solve(radii[:, None] ** powers, rest)])

    def ray(self, across: float, down: float) -> Array:
        """`across` and `down` are shares of the picture's width and height."""
        return self.rays(np.array([across]), np.array([down]))[0]

    def rays(self, across: Array, down: Array) -> Array:
        """One row for each of several points."""
        x, y = (2 * across - 1) * self._half[0], (1 - 2 * down) * self._half[1]
        radius = np.hypot(x, y)
        angle = radius[..., None] ** np.array([1, 3, 5, 7]) @ self._bends
        share = np.sin(angle) / np.maximum(radius, 1e-9)
        return np.stack([x * share, y * share, -np.cos(angle)], -1)


@dataclass(frozen=True)
class OnFloor:
    name: str
    score: float
    at: Array
    """Its middle: x and z, in the frame of the camera's pose."""
    wide_m: float
    high_m: float
    error_m: float
    """How far off it is if the box is wrong by a pixel or two: less from a higher camera."""


def on_floor(lens: Lens, found: Detection, camera_m: Array, camera_turn: Array) -> OnFloor | None:
    """Takes a thing for a ball that lies on the floor (y = 0), which also fits other compact ones.

    `camera_turn` is the 3 x 3 matrix from the camera's frame to the one of `camera_m`. `None` for
    what isn't on the floor or reaches out of the picture.
    """
    left, top, right, bottom = found.box
    if min(found.box) < EDGE or max(found.box) > 1 - EDGE:
        return None
    x, y = found.center
    sides = [lens.ray(*p) for p in ((left, y), (right, y), (x, top), (x, bottom))]
    across, along = (np.arccos(np.clip(a @ b, -1, 1)) / 2 for a, b in (sides[:2], sides[2:]))
    # Detectors take the shadow right under a thing for a part of it.
    along *= 1 - SHADOW
    middle = sides[2] + (sides[3] - sides[2]) * (1 - SHADOW) / 2
    middle = camera_turn @ (middle / np.linalg.norm(middle))
    # Its middle is as high as its radius, and the lowest ray touches it.
    steep = -middle[1] + np.sin(along)
    if steep < 1e-3:
        return None
    away = camera_m[1] / steep
    at = camera_m + away * middle
    return OnFloor(
        found.name,
        found.score,
        at[[0, 2]],
        float(2 * away * np.sin(across)),
        float(2 * away * np.sin(along)),
        float(0.005 * away**2 / camera_m[1]),
    )


def look_closer(detector: Detector, picture: Array, parts: list[tuple[float, ...]]) -> Seen:
    """Finds smaller things than `Detector.detect`, in enlarged parts of the picture: left, top,
    right and bottom, as shares of it. Takes as long as that many pictures. The parts should
    overlap, because a thing has to be whole in one of them."""
    height, width = picture.shape[:2]
    found: list[Detection] = []
    shown = []
    for left, top, right, bottom in parts:
        rows = slice(round(top * height), round(bottom * height))
        seen = detector.detect(picture[rows, round(left * width) : round(right * width)])
        shown.append(seen.model_input)
        size, corner = np.array([right - left, bottom - top] * 2), np.array([left, top] * 2)
        for d in seen.detections:
            if min(d.box) < 2 * EDGE or max(d.box) > 1 - 2 * EDGE:
                continue
            x0, y0, x1, y1 = (float(v) for v in corner + size * d.box)
            found.append(Detection(d.name, d.score, (x0, y0, x1, y1)))
    if found:
        names = sorted({d.name for d in found})
        classes = np.array([names.index(d.name) for d in found])
        boxes, scores = np.array([d.box for d in found]), np.array([d.score for d in found])
        found = [found[i] for i in without_duplicates(boxes, scores, classes, 0.5)]
    return Seen(found, np.hstack(shown))


class FreeFloor:
    """How far the floor goes on in every direction, judged by its colour.

    It learns the colour from what is right in front of the robot, so the camera has to look down at
    some free floor at the bottom of its pictures most of the time.
    """

    COLUMNS, ROWS = 32, 36
    FAR_M = 2.0
    COLOUR = 0.03
    """How much the shares of red and blue may differ from the floor's."""
    BRIGHTNESS = 0.35
    """Largest jump of the logarithm of the brightness from one row to the next."""

    def __init__(self, lens: Lens) -> None:
        across, down = np.meshgrid(
            (np.arange(self.COLUMNS) + 0.5) / self.COLUMNS, (np.arange(self.ROWS) + 1) / self.ROWS
        )
        self._rays = lens.rays(across, down)[::-1]
        self.reset()

    def reset(self) -> None:
        self._known: list[Array] = []

    def look(self, picture: Array, camera_m: Array, camera_turn: Array) -> tuple[Array, Array]:
        """For every column of the picture, where the floor ends (x and z) and whether something is
        there: else it is free as far as `FAR_M`, or not in sight."""
        height, width = (
            n // c for n, c in zip(picture.shape, (self.ROWS, self.COLUMNS), strict=False)
        )
        cells = picture[: height * self.ROWS, : width * self.COLUMNS].astype(np.float32)
        cells = cells.reshape(self.ROWS, height, self.COLUMNS, width, 3).mean((1, 3))[::-1]
        total = cells.sum(-1, keepdims=True) + 15
        colour, bright = cells[..., [0, 2]] / total, np.log(total[..., 0])
        self._known = [*self._known[-60:], colour[:2, 8:-8].reshape(-1, 2)]
        known = np.concatenate(self._known)
        middle = np.median(known, axis=0)
        spread = 4 * np.median(np.abs(known - middle), axis=0)
        same = (np.abs(colour - middle) < np.maximum(spread, self.COLOUR)).all(-1)
        same[1:] &= np.abs(np.diff(bright, axis=0)) < self.BRIGHTNESS

        down = self._rays @ camera_turn.T
        steep = np.maximum(-down[..., 1], 1e-6)
        at = camera_m[[0, 2]] + down[..., [0, 2]] * (camera_m[1] / steep)[..., None]
        near = np.hypot(*np.moveaxis(at - camera_m[[0, 2]], -1, 0)) < self.FAR_M
        near &= down[..., 1] < -1e-3
        free = np.logical_and.accumulate(same & near, axis=0)
        rows, columns = free.sum(0), np.arange(self.COLUMNS)
        blocked = near[np.minimum(rows, self.ROWS - 1), columns]
        return at[np.maximum(rows - 1, 0), columns], blocked


@dataclass(frozen=True)
class Glance:
    """What the pictures of one moment show, in the frame of the robot."""

    taken_s: float
    things: list[OnFloor]
    floor_m: Array
    blocked: Array


class _Pair:
    """Both pictures are one job for the robot's computer."""

    AHEAD = [(0.0, 0.35, 0.5, 0.85), (0.25, 0.35, 0.75, 0.85), (0.5, 0.35, 1.0, 0.85)]
    """Parts of the front picture around the horizon, where small things far away are."""

    def __init__(self, detector: Detector) -> None:
        self.detector = detector

    def detect(self, pictures: tuple[Array, Array, bool]) -> tuple[Seen, Seen | None]:
        front, wrist, raised = pictures
        if not raised:
            return self.detector.detect(front), None
        return look_closer(self.detector, front, self.AHEAD), self.detector.detect(wrist)


class FloorWatcher:
    """For a robot with a camera near the floor, looking ahead (`images`), and one on an arm
    (`wrist_images`), such as `robots_gym.LEKIWI`: what lies on the floor and where, and how far the
    floor is free.

    It takes as long as four pictures, which `vision_s` of the world should say.
    """

    PICTURES = 4

    def __init__(self, detector: Detector, lens: Lens) -> None:
        self.eyes = Eyes(_Pair(detector))  # type: ignore[arg-type]
        self.lens = lens
        self.floor = FreeFloor(lens)
        self.reset()

    def reset(self) -> None:
        self.eyes.reset()
        self.floor.reset()
        self.last: tuple[Seen, Seen | None] | None = None
        self.last_pictures: tuple[Array, Array, bool] | None = None

    def look(
        self,
        signals: Mapping[str, Array],
        cameras: Callable[[float], Sequence[tuple[Array, Array]]],
        raised: bool,
    ) -> Glance | None:
        """Call it with the signals of one robot after every step. `cameras` says where the two were
        at some time: their places above the floor, and the matrices from their frames to the
        robot's. `None` without news. Unless the second camera is `raised`, to look ahead and down
        at the floor, only the first one counts, and only for what is close."""
        pair = {"image": [(signals["images"][0], signals["wrist_images"][0], raised)]}
        result = self.eyes.look({**signals, **pair})  # type: ignore[dict-item]
        if result is None:
            return None
        pair_seen, taken_s = result
        front, wrist = pair_seen  # type: ignore[misc]
        self.last = (front, wrist)
        self.last_pictures = self.eyes.last_picture  # type: ignore[assignment]
        assert self.last_pictures is not None
        poses = cameras(taken_s)
        things = [on_floor(self.lens, d, *poses[0]) for d in front.detections]
        if wrist is not None:
            things += [on_floor(self.lens, d, *poses[1]) for d in wrist.detections]
            floor_m, blocked = self.floor.look(self.last_pictures[1], *poses[1])
        else:
            floor_m, blocked = np.zeros((0, 2)), np.zeros(0, np.bool_)
        return Glance(taken_s, [t for t in things if t is not None], floor_m, blocked)
