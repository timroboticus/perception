"""Puts a YOLO model on this computer, with Ultralytics' own tool in an environment of its own.

    python -m perception.get yolo26n [--folder FOLDER]

Their code and models are licensed under AGPL-3.0 (or a paid licence), unlike this package, which
only reads the resulting file.
"""

import argparse
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

CACHE = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "robots" / "models"
HEIGHT, WIDTH = 384, 640
ULTRALYTICS = "ultralytics==8.4.249"


def model_path(name: str) -> Path:
    """Where `name` is, or a helpful error."""
    path = CACHE / f"{name}.onnx"
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing: run `python -m perception.get {name}`")
    return path


def get(name: str, cache: Path = CACHE) -> Path:
    target = cache / f"{name}.onnx"
    if target.exists():
        return target
    uvx = shutil.which("uvx")
    if uvx is None:
        raise RuntimeError("needs uv: https://docs.astral.sh/uv")
    packages = ["onnx", "onnxslim", "onnxruntime"]
    run = [uvx, "--python", "3.12", "--torch-backend", "cpu", "--from", ULTRALYTICS]
    run += [part for p in packages for part in ("--with", p)]
    with tempfile.TemporaryDirectory() as folder:
        # The tool reports usage unless told not to; its settings live in this folder too.
        env = {**os.environ, "YOLO_CONFIG_DIR": folder}
        subprocess.run([*run, "yolo", "settings", "sync=False"], cwd=folder, env=env, check=True)
        export = ["yolo", "export", f"model={name}.pt", "format=onnx", f"imgsz={HEIGHT},{WIDTH}"]
        subprocess.run([*run, *export], cwd=folder, env=env, check=True)
        cache.mkdir(parents=True, exist_ok=True)
        shutil.move(Path(folder) / f"{name}.onnx", target)
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", help="such as yolo26n (fastest), yolo26s or yolo11n")
    parser.add_argument("--folder", type=Path, default=CACHE)
    args = parser.parse_args()
    print(get(args.name, args.folder))


if __name__ == "__main__":
    main()
