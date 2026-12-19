"""A furnished room in a window, with what YOLO sees. Needs robots-gym.

python examples/room.py MODEL.onnx drive chair 5    # you drive, in room 5
python examples/room.py MODEL.onnx watch chair 5    # the rover drives itself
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
            print(f"New room: find the {self.name}.", flush=True)
        super().__call__(observation, first)
        self.state = "you drive"
        return np.array([[0.0, 0.0, -1.0]], np.float32)


class Game(gym.ObjectTask):
    """Only reaching the object ends a room."""

    def step(self, signals, actions):
        result = super().step(signals, actions)
        result.terminated = result.outcome["success"]
        result.truncated = np.zeros_like(result.terminated)
        if result.terminated[0]:
            print(f"Found it after {signals['time_s'][0, 0]:.0f} s!", flush=True)
        return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("mode", choices=["drive", "watch"])
    parser.add_argument("target", nargs="?", default="chair")
    parser.add_argument("room", nargs="?", type=int, default=1)
    args = parser.parse_args()
    # The rover's motors are rated for less than a full battery gives, which is known.
    warnings.filterwarnings("ignore", module="robots_gym")
    warnings.filterwarnings("ignore", message=".*rover_vision")

    world = gym.WorldConfig(
        robot=gym.ROVER_VISION,
        furnished=True,
        target=args.target,
        picture_px=(640, 360),
        vision_s=0.067,  # YOLO26n on a Raspberry Pi 5, measured by Ultralytics
    )
    mine = args.mode == "drive"
    policy = (You if mine else FindObject)(Detector(args.model, threads=4), args.target)
    task = Game() if mine else gym.ObjectTask()
    gym.view(policy, world, task, seeds=range(args.room, args.room + 100))


if __name__ == "__main__":
    main()
