import numpy as np

from perception import Detection, GoTo


class NoDetector:
    name = "none"
    names = ("chair",)


def test_it_measures_where_a_thing_is() -> None:
    go_to = GoTo(NoDetector(), "chair")  # type: ignore[arg-type]
    depth = np.full(32 * 18, 2.0)
    ahead = Detection("chair", 0.9, (0.4, 0.4, 0.6, 0.6))
    beside = Detection("chair", 0.9, (0.9, 0.4, 1.0, 0.6))

    go_to._before.append((0.0, np.array([0.0, 0.0]), depth))
    assert np.allclose(go_to._where(ahead, 0.0), (0.0, 2.0))
    right, far = go_to._where(beside, 0.0)
    side = 2.0 * 0.9 * np.tan(np.radians(69.4 / 2))
    assert np.allclose((right, far), (np.arctan2(side, 2.0), np.hypot(side, 2.0)))

    # The head is turned a quarter to the left, and looks down.
    go_to._before.append((1.0, np.array([np.pi / 2, -0.5]), depth))
    assert np.allclose(go_to._where(ahead, 1.0), (-np.pi / 2, 2.0 * np.cos(0.5)))
