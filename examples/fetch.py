"""LeKiwi fetches a thing that you name, with its own two cameras. Needs robots-gym.

python examples/fetch.py MODEL.onnx watch "sports ball" 5   # in a window, in room 5
python examples/fetch.py MODEL.onnx exam "sports ball"      # in 30 rooms, without a window
python examples/fetch.py MODEL.onnx script "sports ball"    # the script that knows where all is
"""

import argparse
import json
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
import robots_gym as gym

from perception import Detector, FloorWatcher, Lens

THINGS = {"sports ball": "baseball", "apple": "apple", "cup": "mug_ace"}
"""What fits its hand, as the detector and as the simulator call it."""
EXAM_ROOMS = range(40_000, 40_030)
TIME_LIMIT_S = 180.0
MODEL_S = 0.067  # YOLO26n on its Raspberry Pi 5, measured by Ultralytics


def world(name: str, *, pictures: bool = True) -> gym.WorldConfig:
    return gym.WorldConfig(
        robot=gym.LEKIWI,
        furnished=True,
        room_size_m=(5.0, 7.0),
        robot_radius_m=0.3,
        thing=THINGS.get(name, name),
        battery_soc=(1.0, 1.0),
        lighting=("office", "home"),
        picture_px=(640, 360) if pictures else None,
        picture_hz=1 / (FloorWatcher.PICTURES * MODEL_S) if pictures else None,
        vision_s=FloorWatcher.PICTURES * MODEL_S if pictures else None,
    )


class Fetch:
    """Eyes and rule together: signals in, action out."""

    def __init__(self, detector: Detector, name: str, config) -> None:
        # The lens of `arducam-b0454-wide-usb`.
        self.watcher = FloorWatcher(detector, Lens(2.1, (3.6288, 2.7216), (95.0, 76.0, 110.0)))
        self.rule = gym.FetchSeenRule(config, name)

    def __call__(self, signals, first: bool):
        if first:
            self.watcher.reset()
            self.rule.reset()
        rule = self.rule
        seen = self.watcher.look(signals, rule.cameras, rule.watching) if not first else None
        view = None
        if seen is not None:
            view = gym.View(seen.taken_s, seen.things, seen.floor_m, seen.blocked)
        return rule(signals, view)


class Show(gym.Task):
    """Nothing ends a room. Also the policy."""

    observation_size = 1

    def __init__(self, detector: Detector, name: str) -> None:
        self.detector, self.name = detector, name

    def bind(self, config, num_envs):
        self.fetch = Fetch(self.detector, self.name, config)

    def reset(self, signals, mask):
        self.signals, self.said = signals, ""
        print(f"It looks for the {self.name}. R restarts this room, N goes to another one.")

    def observe(self, signals):
        self.signals = signals
        return np.zeros((1, 1), np.float32)

    def step(self, signals, actions):
        never = np.zeros(1, np.bool_)
        return gym.StepResult(np.zeros(1, np.float32), never, never, {})

    def __call__(self, observation, first):
        action = self.fetch(self.signals, first)
        step = self.fetch.rule.step
        if step != self.said:
            self.said = step
            print(f"{self.signals['time_s'][0, 0]:5.1f} s: {step}", flush=True)
        return action

    def panels(self):
        watcher, rule = self.fetch.watcher, self.fetch.rule
        if watcher.last is None or watcher.last_pictures is None:
            return None
        target = rule.target
        doing = rule.step if target is None else f"{rule.step}, {target.worth:.1f} sure"
        (front, wrist), pictures = watcher.last, watcher.last_pictures
        return [
            (f"{self.name}: {doing}", pictures[0], self.marks(front)),
            ("Wrist camera", pictures[1], self.marks(wrist) if wrist else []),
        ]

    def marks(self, seen):
        found = seen.detections
        return [(*d.box, f"{d.name} {d.score:.0%}", d.name == self.name) for d in found]


def visit(env: gym.RobotVectorEnv, act, room: int) -> dict:
    """One try in one room. What the robot did is judged with what it can't know."""
    _, info = env.reset(options={"episode_seeds": [room]})
    signals = before = info["signals"]
    first, over = True, False
    start_s, held_s, steps = float(signals["time_s"][0, 0]), 0.0, []
    while not over:
        before = signals
        action, step = act(signals, first)
        if not steps or steps[-1][1] != step:
            steps.append((round(float(signals["time_s"][0, 0]) - start_s, 1), step))
        _, _, ended, late, info = env.step(action)
        signals, first, over = info["signals"], False, bool(ended[0] or late[0])
        held_s += float(before["true_held"][0, 0]) / env.world.control_hz
    return {
        "room": room,
        "outcome": next(name for name, hit in info["outcome"].items() if hit[0]),
        "time_s": round(float(before["time_s"][0, 0]) - start_s, 1),
        "held_s": round(held_s, 1),
        "touching_s": round(float(before["touching_s"][0, 0]), 1),
        "steps": steps,
    }


def why(result: dict) -> str:
    """Where it failed."""
    if result["outcome"] == "success":
        return "brought back"
    if result["outcome"] != "timeout":
        return result["outcome"]
    steps = [step for _, step in result["steps"]]
    if result["held_s"] > 1.0:
        return "not brought back" if "lower" in steps else "lost"
    if "pick" in steps:
        return "not grabbed"
    return "not reached" if "approach" in steps else "not found"


def exam(name: str, detector: Detector | None, rooms: range, out: Path | None) -> None:
    task = gym.FetchTask(time_limit_s=TIME_LIMIT_S)
    env = gym.RobotVectorEnv(1, world(name, pictures=detector is not None), task, threads=1)
    config = env.sim_config
    script = gym.FetchRule(config) if detector is None else None
    fetch = None if detector is None else Fetch(detector, name, config)

    def act(signals, first):
        if fetch is not None:
            return fetch(signals, first), fetch.rule.step
        assert script is not None
        return script(signals, np.array([first])), script.steps()[0]

    results = []
    for room in rooms:
        result = visit(env, act, room)
        results.append(result)
        print(
            f"room {room}: {why(result)} after {result['time_s']:.0f} s, touched something for "
            f"{result['touching_s']:.1f} s; {' '.join(f'{s}@{t:.0f}' for t, s in result['steps'])}",
            flush=True,
        )
        if out:
            out.write_text(json.dumps(results))
    print(f"{name}: {dict(Counter(why(r) for r in results))} of {len(results)}")
    took = [r["time_s"] for r in results if r["outcome"] == "success"]
    if took:
        print(f"{np.median(took):.0f} s in the middle, {max(took):.0f} s at most")
    print(f"touched something in {sum(r['touching_s'] > 0 for r in results)} rooms")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("model")
    parser.add_argument("mode", choices=["watch", "exam", "script"])
    parser.add_argument("name", nargs="?", default="sports ball", help=", ".join(THINGS))
    parser.add_argument("room", nargs="?", type=int, default=1)
    parser.add_argument("--rooms", type=int, nargs=2, metavar=("FROM", "TO"))
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    warnings.filterwarnings("ignore", module="robots_gym")
    rooms = range(*args.rooms) if args.rooms else EXAM_ROOMS
    if args.mode == "script":
        return exam(args.name, None, rooms, args.out)
    detector = Detector(args.model, threads=2)
    if args.mode == "exam":
        return exam(args.name, detector, rooms, args.out)
    show = Show(detector, args.name)
    gym.view(show, world(args.name), show, seeds=range(args.room, args.room + 100))


if __name__ == "__main__":
    main()
