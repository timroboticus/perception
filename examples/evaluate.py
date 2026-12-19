"""How often `FindObject` reaches what it looks for, in rooms it has never seen. Needs robots-gym.

python examples/evaluate.py MODEL.onnx --rooms 200
"""

import argparse
import json
import warnings
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import robots_gym as gym

from perception import Detector, FindObject

TARGETS = ["chair", "potted plant", "vase", "bowl", "bed", "bottle", "cat", "suitcase"]
TARGETS += ["horse", "cup"]


def visit(
    detector: Detector, target: str, rooms: list[int], args: argparse.Namespace
) -> list[dict]:
    world = gym.WorldConfig(
        robot=gym.ROVER_VISION,
        furnished=True,
        target=target,
        picture_px=(640, 360),
        vision_s=args.vision_s,
    )
    env = gym.RobotVectorEnv(1, world, gym.ObjectTask(time_limit_s=args.time_limit))
    driver = FindObject(detector, target)
    results = []
    for room in rooms:
        observation, info = env.reset(options={"episode_seeds": [room]})
        light = gym.LIGHTING[int(info["signals"]["lighting"][0, 0])]
        first, over, steps = True, False, 0
        while not over:
            # When a room ends, the signals are already those of the next one.
            before = info["signals"]
            observation, _, ended, late, info = env.step(driver(observation, first))
            first, over, steps = False, bool(ended[0] or late[0]), steps + 1
        results.append(
            {
                "target": target,
                "light": light,
                "room": room,
                "outcome": next(name for name, hit in info["outcome"].items() if hit[0]),
                "state": driver.state,
                "time_s": steps / world.control_hz,
                "distance_m": round(float(before["true_distance_m"][0, 0]), 2),
            }
        )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("--rooms", type=int, default=200)
    parser.add_argument("--seed", type=int, default=100_000)
    parser.add_argument("--time-limit", type=float, default=90.0, help="seconds per room")
    parser.add_argument("--at-once", type=int, default=6)
    parser.add_argument("--vision-s", type=float, default=0.067, help="per picture, on the robot")
    parser.add_argument("--out", type=Path, help="writes every room as JSON")
    args = parser.parse_args()
    warnings.filterwarnings("ignore", message=".*rover_vision")

    detector = Detector(args.model, threads=2)
    rooms = list(range(args.seed, args.seed + args.rooms // len(TARGETS)))
    with ThreadPoolExecutor(args.at_once) as pool:
        visits = [pool.submit(visit, detector, target, rooms, args) for target in TARGETS]
        results = []
        for target, done in zip(TARGETS, visits, strict=True):
            results += done.result()
            reached = sum(r["outcome"] == "success" for r in done.result())
            print(f"{target}: {reached} of {len(rooms)}", flush=True)

    for key in ("light", "outcome"):
        groups = defaultdict(list)
        for r in results:
            groups[r[key]].append(r["outcome"] == "success")
        print(f"\n{key}")
        for name, reached in sorted(groups.items()):
            print(f"  {name:20} {sum(reached):4} of {len(reached):4}")
    lost = Counter((r["outcome"], r["state"]) for r in results if r["outcome"] != "success")
    print("\nnot reached, by what it was doing:", dict(lost))
    if args.out:
        args.out.write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
