"""A furnished room in a window, with what YOLO sees. Needs robots-gym.

python examples/room.py MODEL.onnx drive chair 5    # you drive, in room 5
python examples/room.py MODEL.onnx watch chair 5    # the rover drives itself
python examples/room.py MODEL.onnx sandbox rover 5     # you drive, and nothing ends the room
python examples/room.py MODEL.onnx sandbox humanoid 5  # you walk
python examples/room.py MODEL.onnx roam 5              # the humanoid walks by itself
python examples/room.py MODEL.onnx sandbox humanoid 5 --stairs 10  # with steps of 10 cm
"""

import argparse
import warnings

import numpy as np
import robots_gym as gym

from perception import Detector, FindObject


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


def walk(seeds: range, *, by_itself: bool, stairs_cm: float | None) -> None:
    world = gym.WorldConfig(
        robot=gym.HUMANOID,
        furnished=True,
        room_size_m=(5.0, 7.0),
        robot_radius_m=0.3,
        battery_soc=(1.0, 1.0),
        picture_px=(320, 180),
        stairs_m=None if stairs_cm is None else (stairs_cm / 100, stairs_cm / 100),
    )
    task = Walk(by_itself=by_itself)
    gym.view(task, world, task, seeds)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("mode", choices=["drive", "watch", "sandbox", "roam"])
    parser.add_argument("target", nargs="?", help="an object, or in the sandbox a robot")
    parser.add_argument("room", nargs="?", type=int, default=1)
    parser.add_argument("--stairs", type=float, metavar="CM", help="steps this high (humanoid)")
    args = parser.parse_args()
    # The rover's motors are rated for less than a full battery gives, which is known.
    warnings.filterwarnings("ignore", module="robots_gym")
    warnings.filterwarnings("ignore", message=".*rover_vision")

    sandbox = args.mode == "sandbox"
    if args.mode == "roam" and args.target:
        args.room = int(args.target)
    seeds = range(args.room, args.room + 100)
    if args.mode == "roam" or (sandbox and args.target == "humanoid"):
        return walk(seeds, by_itself=not sandbox, stairs_cm=args.stairs)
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
