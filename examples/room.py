"""A furnished room in a window, with what YOLO sees. Needs robots-gym.

python examples/room.py MODEL.onnx drive chair 5    # you drive, in room 5
python examples/room.py MODEL.onnx watch chair 5    # the rover drives itself
python examples/room.py MODEL.onnx sandbox rover 5     # you drive, and nothing ends the room
python examples/room.py MODEL.onnx sandbox humanoid 5  # you walk
python examples/room.py MODEL.onnx roam 5              # the humanoid walks by itself
python examples/room.py MODEL.onnx sandbox humanoid 5 --stairs 10  # with steps of 10 cm
python examples/room.py MODEL.onnx sandbox rover 5 --wind 12 --dust 8  # in a dust storm
python examples/room.py MODEL.onnx course 5            # the humanoid runs an agility course
python examples/room.py MODEL.onnx goto chair 5        # the humanoid walks to the chair
python examples/room.py MODEL.onnx make kitchen 5 --mess 2  # you walk in a room from a recipe
"""

import argparse
import warnings
from typing import Any

import numpy as np
import robots_gym as gym

from perception import Detector, FindObject, GoTo


class You(FindObject):
    """Shows what the detector sees, and leaves the driving to the keyboard."""

    def __call__(self, observation, first):
        if first:
            self.greet()
        super().__call__(observation, first)
        self.state = "you drive"
        return np.array([[0.0, 0.0, -1.0]], np.float32)

    def greet(self) -> None:
        print(f"New room: find the {self.name}.", flush=True)


class Player(You):
    """Looks for nothing in particular."""

    def __init__(self, detector: Detector) -> None:
        super().__init__(detector, detector.names[0])
        self.name = "anything"

    def greet(self) -> None:
        print("R restarts this room, N goes to another one.", flush=True)


class Game(gym.ObjectTask):
    """Only reaching the object ends a room."""

    def step(self, signals, actions):
        result = super().step(signals, actions)
        result.terminated = result.outcome["success"]
        result.truncated = np.zeros_like(result.terminated)
        if result.terminated[0]:
            print(f"Found it after {signals['time_s'][0, 0]:.0f} s!", flush=True)
        return result


class Sandbox(gym.ObjectTask):
    """Nothing ends a room: not touching things, tipping over, or time."""

    def step(self, signals, actions):
        result = super().step(signals, actions)
        result.terminated = np.zeros_like(result.terminated)
        result.truncated = np.zeros_like(result.truncated)
        return result


class Walk(gym.Task):
    """A humanoid in a room that nothing ends. `panels` shows its depth camera."""

    observation_size = 1
    DOING = ("walking", "fallen", "getting up", "climbing")

    def __init__(self, *, by_itself: bool) -> None:
        self.by_itself = by_itself

    def bind(self, config, num_envs):
        self.action = np.zeros((1, config.action_size), np.float32)
        self.action[0, 3] = self.by_itself

    def reset(self, signals, mask):
        self.signals = signals
        if self.by_itself:
            print("It finds its own way. Hold W/A/S/D to steer it yourself.", flush=True)
        else:
            print("W/S walk, A/D turn, Q/E step sideways, I/J/K/L move the head.", flush=True)
            print("Z/X close or open the left/right gripper, F holds the arms ahead.", flush=True)
        print("P shoves it, R restarts this room, N goes to another one.", flush=True)

    def observe(self, signals):
        self.signals = signals
        return np.zeros((1, 1), np.float32)

    def step(self, signals, actions):
        never = np.zeros(1, np.bool_)
        return gym.StepResult(np.zeros(1, np.float32), never, never, {})

    def __call__(self, observation, first):
        return self.action

    def panels(self):
        doing = self.DOING[int(self.signals["mode"][0, 0])]
        near = 1 - np.nan_to_num(self.signals["depth_m"][0], nan=3.0).reshape(18, 32) / 3
        blue = np.stack([60 + 160 * near, 40 + 190 * near, 90 + 110 * near], -1).astype(np.uint8)
        blue = blue.repeat(10, 0).repeat(10, 1)
        return [(f"Depth, brighter is nearer ({doing})", blue, [])]


class Course(Walk):
    """Finds the post of an agility course by itself, or you steer. Times each try."""

    THERE_M = 0.6

    def __init__(self) -> None:
        super().__init__(by_itself=True)
        self.best: dict[bytes, float] = {}

    def bind(self, config, num_envs):
        super().bind(config, num_envs)
        self.action[0, 3] = -1.0

    def reset(self, signals, mask):
        self.signals = signals
        self.start_s, self.took_s, self.fell = signals["time_s"][0, 0], None, False
        self.course = signals["goal"].tobytes()
        print("It looks for the post. Hold W/A/S/D and I/J/K/L to do it yourself.", flush=True)
        print("R tries this course again, N goes to another one.", flush=True)

    def observe(self, signals):
        if self.took_s is None:
            self.fell |= signals["mode"][0, 0] == 1
            if signals["true_distance_m"][0, 0] < self.THERE_M:
                self.took_s = signals["time_s"][0, 0] - self.start_s
                clean = not self.fell and signals["touching_s"][0, 0] == 0
                if clean:
                    best = min(self.took_s, self.best.get(self.course, np.inf))
                    self.best[self.course] = best
                how = "clean" if clean else "fell" if self.fell else "touched something"
                print(f"There after {self.took_s:.1f} s: {how}.", flush=True)
        return super().observe(signals)

    def panels(self):
        [(title, picture, marks)] = super().panels()
        time_s = self.took_s or self.signals["time_s"][0, 0] - self.start_s
        touched_s = self.signals["touching_s"][0, 0]
        state = f"{time_s:.1f} s, touched for {touched_s:.1f} s"
        if self.course in self.best:
            state += f", best {self.best[self.course]:.1f} s"
        return [(f"{state}\n{title}", picture, marks)]


class Errand(Walk):
    """Walks to an object that the detector finds in what its camera sees."""

    THERE_M = 0.7

    def __init__(self, detector: Detector, name: str) -> None:
        super().__init__(by_itself=True)
        self.go_to = GoTo(detector, name)

    def reset(self, signals, mask):
        self.signals, self.there = signals, False
        self.go_to.reset()
        print(f"It looks for the {self.go_to.name}. Hold W/A/S/D to steer it yourself.", flush=True)

    def observe(self, signals):
        if not self.there and signals["true_distance_m"][0, 0] < self.THERE_M:
            self.there = True
            print(f"There after {signals['time_s'][0, 0]:.0f} s.", flush=True)
        return super().observe(signals)

    def __call__(self, observation, first):
        return self.go_to(self.signals)

    def panels(self):
        eyes, name = self.go_to.eyes, self.go_to.name
        if eyes.last is None or eyes.last_picture is None:
            return super().panels()
        marks = [(*d.box, f"{d.name} {d.score:.0%}", d.name == name) for d in eyes.last.detections]
        state = "looking" if self.go_to.place is None else f"{self.go_to.place[1]:.1f} m when seen"
        return [(f"To the {name}: {state}", eyes.last_picture, marks), *super().panels()]


def errand(seeds: range, detector: Detector, name: str) -> None:
    world = gym.WorldConfig(
        robot=gym.HUMANOID,
        furnished=True,
        target=name,
        fine_depth=True,
        room_size_m=(5.0, 7.0),
        robot_radius_m=0.3,
        battery_soc=(1.0, 1.0),
        lighting=("office", "home"),
        picture_px=(640, 360),
        vision_s=0.1,  # YOLO26n on its mini PC, an estimate
    )
    task = Errand(detector, name)
    gym.view(task, world, task, seeds)


def weather(wind_mps: float | None, visibility_m: float | None) -> dict[str, Any]:
    """Settings of a world with wind, and with dust in the air and on the floor."""
    settings: dict[str, Any] = {}
    if wind_mps is not None:
        settings["wind_mps"] = (wind_mps, wind_mps)
    if visibility_m is not None:
        settings |= {"visibility_m": (visibility_m, visibility_m), "floor_friction": (0.3, 0.5)}
    return settings


def course(seeds: range, *, furnished: bool) -> None:
    world = gym.WorldConfig(
        robot=gym.HUMANOID,
        course=True,
        arena_size_m=10.0,
        furnished=furnished,
        room_size_m=(5.0, 7.0),
        robot_radius_m=0.3,
        battery_soc=(1.0, 1.0),
        lighting=("office", "home"),
        picture_px=(320, 180),
    )
    task = Course()
    gym.view(task, world, task, seeds)


def walk(
    seeds: range,
    *,
    by_itself: bool,
    stairs_cm: float | None,
    weather: dict[str, Any],
    room_type: str | None = None,
    mess: int | None = None,
) -> None:
    world = gym.WorldConfig(
        robot=gym.HUMANOID,
        furnished=True,
        room_type=room_type,
        mess=mess,
        room_size_m=(5.0, 7.0),
        robot_radius_m=0.3,
        battery_soc=(1.0, 1.0),
        picture_px=(320, 180),
        stairs_m=None if stairs_cm is None else (stairs_cm / 100, stairs_cm / 100),
        hands=not by_itself,
        **weather,
    )
    task = Walk(by_itself=by_itself)
    gym.view(task, world, task, seeds)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument(
        "mode", choices=["drive", "watch", "sandbox", "roam", "course", "goto", "make"]
    )
    parser.add_argument(
        "target", nargs="?", help="an object, in the sandbox a robot, or a room type"
    )
    parser.add_argument("room", nargs="?", type=int, default=1)
    parser.add_argument("--stairs", type=float, metavar="CM", help="steps this high (humanoid)")
    parser.add_argument("--wind", type=float, metavar="MPS", help="wind in the sandbox")
    parser.add_argument("--dust", type=float, metavar="VISIBILITY_M", help="dust in the sandbox")
    parser.add_argument("--furnished", action="store_true", help="a course in a room")
    parser.add_argument("--mess", type=int, choices=range(4), help="0 tidy to 3 (make)")
    args = parser.parse_args()
    # The rover's motors are rated for less than a full battery gives, which is known.
    warnings.filterwarnings("ignore", module="robots_gym")
    warnings.filterwarnings("ignore", message=".*rover_vision")

    sandbox = args.mode == "sandbox"
    if not sandbox and args.mode != "make" and (args.wind is not None or args.dust is not None):
        parser.error("only the sandbox has wind and dust")
    storm = weather(args.wind, args.dust)
    if args.mode in ("roam", "course") and args.target:
        args.room = int(args.target)
    seeds = range(args.room, args.room + 100)
    if args.mode == "make":
        kind = args.target or "living"
        if kind not in gym.ROOM_TYPES:
            parser.error(f"no room type `{kind}`, only: {', '.join(gym.ROOM_TYPES)}")
        return walk(
            seeds, by_itself=False, stairs_cm=None, weather=storm, room_type=kind, mess=args.mess
        )
    if args.mode == "course":
        return course(seeds, furnished=args.furnished)
    if args.mode == "goto":
        return errand(seeds, Detector(args.model, threads=4), args.target or "chair")
    if args.mode == "roam" or (sandbox and args.target == "humanoid"):
        return walk(seeds, by_itself=not sandbox, stairs_cm=args.stairs, weather=storm)
    if args.stairs is not None:
        parser.error("only the humanoid can have stairs")
    if sandbox and args.target not in (None, "rover"):
        parser.error(f"the sandbox has no robot `{args.target}`, only: rover, humanoid")
    target = None if sandbox else args.target or "chair"
    world = gym.WorldConfig(
        robot=gym.ROVER_VISION,
        furnished=True,
        target=target,
        battery_soc=(1.0, 1.0) if sandbox else gym.WorldConfig.battery_soc,
        picture_px=(640, 360),
        vision_s=0.067,  # YOLO26n on a Raspberry Pi 5, measured by Ultralytics
        **storm,
    )
    detector = Detector(args.model, threads=4)
    if target is None:
        policy, task = Player(detector), Sandbox()
    elif args.mode == "drive":
        policy, task = You(detector, target), Game()
    else:
        policy, task = FindObject(detector, target), gym.ObjectTask()
    gym.view(policy, world, task, seeds=seeds)


if __name__ == "__main__":
    main()
