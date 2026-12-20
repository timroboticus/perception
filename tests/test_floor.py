import numpy as np

from perception import Detection, FreeFloor, Lens, on_floor
from perception.floor import SHADOW

LENS = Lens(2.1, (3.6288, 2.7216), (95.0, 76.0, 110.0))
HIGH_M = 0.3
CAMERA_M = np.array([0.0, HIGH_M, 0.0])


def turn(down_deg: float) -> np.ndarray:
    sin, cos = np.sin(np.radians(-down_deg)), np.cos(np.radians(down_deg))
    return np.array([[1, 0, 0], [0, cos, -sin], [0, sin, cos]])


def test_the_lens_has_its_angles_of_view() -> None:
    right, top = LENS.ray(1.0, 0.5), LENS.ray(0.5, 0.0)
    assert np.allclose(np.degrees(np.arctan2(right[0], -right[2])), 47.5)
    assert np.allclose(np.degrees(np.arctan2(top[1], -top[2])), 38.0)


def test_a_ball_is_where_it_lies() -> None:
    radius, away = 0.04, 1.0
    middle = np.arctan2(HIGH_M - radius, away)
    half = np.arcsin(radius / np.hypot(HIGH_M - radius, away))
    shares = np.linspace(0, 1, 20_001)
    down = -np.arctan2(*LENS.rays(np.full_like(shares, 0.5), shares)[:, [1, 2]].T * [[1], [-1]])
    top, bottom = np.interp([middle - half, middle + half], down, shares)
    bottom = top + (bottom - top) / (1 - SHADOW)
    across = np.arctan2(*LENS.rays(shares, np.full_like(shares, 0.5))[:, [0, 2]].T * [[1], [-1]])
    left, right = np.interp([-half, half], across, shares)

    ball = on_floor(LENS, Detection("ball", 0.9, (left, top, right, bottom)), CAMERA_M, turn(0))
    assert ball is not None
    assert np.allclose(ball.at, (0.0, -away), atol=0.01)
    assert np.allclose((ball.wide_m, ball.high_m), 2 * radius, atol=0.01)
    assert on_floor(LENS, Detection("lamp", 0.9, (0.4, 0.1, 0.5, 0.2)), CAMERA_M, turn(0)) is None


def test_the_floor_ends_where_its_colour_does() -> None:
    picture = np.full((360, 640, 3), (150, 120, 90), np.uint8)
    picture[:200, 320:] = (90, 120, 150)
    floor_m, blocked = FreeFloor(LENS).look(picture, CAMERA_M, turn(20))
    far = np.hypot(*floor_m.T)
    assert not blocked[:16].any() and (far[:16] > 1.6).all()
    assert blocked[16:].all() and (far[16:] < 1.2).all()
