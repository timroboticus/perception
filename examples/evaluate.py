"""How often `FindObject` reaches what it looks for, in rooms it has never seen. Needs robots-gym.

python examples/evaluate.py MODEL.onnx                                # a first impression
python examples/evaluate.py MODEL.onnx --rooms 200 --time-limit 90    # a number to quote

A room goes the same way every time, so a few rooms do show what a change made better or worse:
add `--out before.json`, change something, then `--compare before.json`.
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


def visit(detector: Detector, target: str, room: int, args: argparse.Namespace) -> dict:
    world = gym.WorldConfig(
        robot=gym.ROVER_VISION,
        furnished=True,
        target=target,
        picture_px=(640, 360),
        vision_s=args.vision_s,
    )
    env = gym.RobotVectorEnv(1, world, gym.ObjectTask(time_limit_s=args.time_limit), threads=1)
    driver = FindObject(detector, target)
    observation, info = env.reset(options={"episode_seeds": [room]})
    light = gym.LIGHTING[int(info["signals"]["lighting"][0, 0])]
    before, first, over, steps = info["signals"], True, False, 0
    while not over:
        # When a room ends, the signals are already those of the next one.
        before = info["signals"]
        observation, _, ended, late, info = env.step(driver(observation, first))
        first, over, steps = False, bool(ended[0] or late[0]), steps + 1
    return {
        "target": target,
        "light": light,
        "room": room,
        "outcome": next(name for name, hit in info["outcome"].items() if hit[0]),
        "state": driver.state,
        "time_s": steps / world.control_hz,
        "distance_m": round(float(before["true_distance_m"][0, 0]), 2),
    }


def reached(results: list[dict]) -> int:
    return sum(r["outcome"] == "success" for r in results)


def likely_range(hits: int, total: int) -> tuple[float, float]:
    """Where the share in all rooms is, 95% sure (Wilson's interval)."""
    z2 = 1.96**2
    middle = (hits + z2 / 2) / (total + z2)
    margin = (z2 * (hits * (total - hits) / total + z2 / 4)) ** 0.5 / (total + z2)
    return middle - margin, middle + margin


def compare(old: list[dict], new: list[dict]) -> None:
    before = {(r["target"], r["room"]): r["outcome"] for r in old}
    both = [r for r in new if (r["target"], r["room"]) in before]
    print(f"\nof {len(both)} rooms that were visited before:")
    for title, now in (("now reached", True), ("no longer reached", False)):
        rooms = [
            f"{r['target']} {r['room']}"
            for r in both
            if (r["outcome"] == "success") is now
            and (before[r["target"], r["room"]] == "success") is not now
        ]
        print(f"  {title}: {len(rooms)}", *rooms, sep="\n    ")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("--rooms", type=int, default=10)
    parser.add_argument("--seed", type=int, default=100_000)
    parser.add_argument("--time-limit", type=float, default=45.0, help="seconds per room")
    parser.add_argument("--at-once", type=int, default=6)
    parser.add_argument("--vision-s", type=float, default=0.067, help="per picture, on the robot")
    parser.add_argument("--out", type=Path, help="writes every room as JSON")
    parser.add_argument("--compare", type=Path, help="what --out wrote earlier, same time limit")
    args = parser.parse_args()
    warnings.filterwarnings("ignore", message=".*rover_vision")

    detector = Detector(args.model, threads=1)
    rooms = range(args.seed, args.seed + args.rooms // len(TARGETS))
    with ThreadPoolExecutor(args.at_once) as pool:
        visits = {t: [pool.submit(visit, detector, t, r, args) for r in rooms] for t in TARGETS}
        results = []
        for target, done in visits.items():
            found = [v.result() for v in done]
            results += found
            print(f"{target}: {reached(found)} of {len(found)}", flush=True)

    low, high = likely_range(reached(results), len(results))
    print(f"\nreached {reached(results)} of {len(results)}; in all rooms {low:.0%} to {high:.0%}")
    for key in ("light", "outcome"):
        groups = defaultdict(list)
        for r in results:
            groups[r[key]].append(r)
        print(f"\n{key}")
        for name, group in sorted(groups.items()):
            print(f"  {name:20} {reached(group):4} of {len(group):4}")
    lost = Counter((r["outcome"], r["state"]) for r in results if r["outcome"] != "success")
    print("\nnot reached, by what it was doing:", dict(lost))
    if args.compare:
        compare(json.loads(args.compare.read_text()), results)
    if args.out:
        args.out.write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
