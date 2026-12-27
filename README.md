# perception

Runs vision models that other people made on what a simulated robot sees, and has a program that drives
to an object by name.

Models are read as ONNX files with ONNX Runtime. `python -m perception.get yolo26n` makes one with
Ultralytics' own tool, in a separate environment. Their code and models are AGPL-3.0 (or a paid
licence), so this package neither contains nor imports them; their terms apply if you pass a model on.

## Public API

Everything other modules and users may rely on. If it's not listed here, it's internal.

- `Detector(path, min_score=0.25, threads=0, decode=decode_yolo)`: `detect(picture)` takes height × width × 3
  bytes and gives a `Seen` with `detections` (`name`, `score`, `box` as left, top, right, bottom in
  shares of the picture) and `model_input`, exactly what the model was given. Input size and names come
  from the file. A model with another output than YOLO's needs its own `decode` function.
- `Eyes(detector)`: runs it in the background, and hands over a result only once the simulated onboard
  computer would have finished it. Call `look(observation)` after every step with the observation of
  `robots_gym.ObjectTask`. It returns `None`, or a new `Seen` and the time its picture was taken. One
  `Eyes` serves one robot: for a batch, make one for each and give it rows `i : i + 1` of every array.
  Anything else raises `ValueError`. `reset()` it when an episode starts.
- `FindObject(detector, name)`: a policy for `robots_gym.ObjectTask` that drives one robot. Hand-written, not trained. It looks
  around, drives to what the detector calls `name`, and avoids what the distance sensors see. Its
  `panels()` show what the model sees in the viewer.
- `GoTo(detector, name)`: sends `robots_gym.HUMANOID` to an object. It finds `name` in the colour pictures, measures how far
  away it is with the depth camera, and tells the robot, which walks there by itself. Call it with the signals of one
  robot after every step, and it returns the action; `reset()` it when an episode starts. The world needs `picture_px` and
  `vision_s`, and should have `fine_depth=True`.
- `FloorWatcher(detector, lens)`: what lies on the floor and where, for a robot with one camera near the floor and one on its arm, such as
  `robots_gym.LEKIWI`. `look(signals, cameras, raised)` after every step returns `None` or a `Glance`: `things` (`OnFloor`: `name`, `score`, `at` as x and z in the frame of the
  robot, `wide_m`, `high_m`, `error_m`), and for 32 directions how far the floor is free (`floor_m`) and whether something is there
  (`blocked`). `cameras(time_s)` has to say where the cameras were, and `raised` whether the one on the arm looks ahead. It looks at three
  enlarged parts of the front picture and at the other picture, so the world's `vision_s` should be that of four pictures.
- Its parts: `Lens(focal_mm, sensor_mm, view_deg)` turns places in a picture into directions, `on_floor(lens, detection, camera_m,
  camera_turn)` finds a thing on the floor, `look_closer(detector, picture, parts)` sees smaller things, and `FreeFloor(lens)` follows the
  floor by its colour.
- `python -m perception.get NAME [--folder FOLDER]`, and `model_path(NAME)` for where it is by default.
- `examples/room.py`: drive through furnished rooms yourself, with or without a goal, or watch `FindObject`.
- `examples/fetch.py`: LeKiwi finds a thing that you name with its own cameras, and brings it back to where it started. See below.
- `examples/evaluate.py`: how often `FindObject` reaches its object in rooms it has never seen.
  By default it visits 10 rooms in about a minute, which only gives the share of all rooms within about
  25 percentage points; `--rooms 200 --time-limit 90` gives a number to quote. Rooms go the same way
  every time, so `--out before.json` and later `--compare before.json` show which ones a change won or
  lost.

## Fetching what is named

```sh
python examples/fetch.py MODEL.onnx watch "sports ball" 5   # in a window, in room 5
python examples/fetch.py MODEL.onnx exam "sports ball"      # in 30 rooms, without a window
python examples/fetch.py MODEL.onnx script "sports ball"    # the script that knows where everything is
```

It needs `$ROBOTS_OBJECTS`. The rooms of the exam are numbers 40000 to 40029 for every object and for the script, none left out, and none of them
was used while the program was written, which was done in rooms below 1000. They are 5 to 7 m wide, with the light of an office or a home and a full battery. The
thing is the only one of its class, and lies 0.8 to 3 m from the start with a straight way to it, 0.6 m wide, that is free. The robot isn't told
any of this, except that it doesn't look farther than 3.4 m from the start. It has 3 minutes. Brought back means: within 10 cm of the start, on the
floor and let go of.

| Object | With its own senses | Script that knows where everything is |
| --- | --- | --- |
| `sports ball` (a baseball) | 19 of 30 brought back, 61 s in the middle, 108 s at most | 29 of 30, 21 s, 74 s at most |
| `apple` | 1 of the first 9, 55 s. Not finished | 29 of 30, 52 s, 116 s at most |

Where it fails with the ball: in 6 rooms it drove into something that it hadn't noticed and tipped over, 5 of them before it ever held the ball.
In 5 it put the ball down, believing that it was in the right place, but it wasn't within 10 cm. It touched something in 10 rooms. About half of
its grabs miss (25 of 53 held), and it tries again.

With the apple it tipped over in 6 of the 9 rooms, didn't get hold of it in 1 and didn't bring it back in 1. The other 21 rooms haven't been run.

Other names than these two work only for things that the detector knows and that are narrow enough for the hand. Cups and clocks are found, but the
grasp from above doesn't hold them.

## Usage

```sh
uv init --python 3.12 my-project && cd my-project
uv add "perception @ git+https://github.com/timroboticus/perception@v0.10.0"
```

Name Python 3.12 as above: onnxruntime has no build for the newest Python (3.15). The examples also need
robots-gym: add its wheel (see its README), or instead
[training](https://github.com/timroboticus/training), which brings robots-gym along. Adding both the wheel
and training is a conflict.

## Development

```sh
go-task sync                       # install dependencies
go-task sync EXTRA=cuda            # run models on an NVIDIA card
go-task check                      # ruff, pyright, pytest
```

## License

[MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option.
