# perception (Python module)

Other people's vision models on simulated robots: on top of `robots-gym`, see the root
`docs/architecture.md`.

This module follows the root `CLAUDE.md` (outside-in rule, conventions). Rules here add to it.

## Commands

- `go-task sync`: install deps (`EXTRA=cuda` for models on the GPU).
- `go-task check`: must pass before every commit (ruff, pyright, pytest).
- `go-task fmt`: format and autofix.
- Run anything with `uv run ...`; never `pip install` into the environment.

## Rules

- The public API is what `README.md` documents. Update it in the same change as the code.
- Code lives in `src/perception/`, tests in `tests/`. Type-annotate public functions.
- Add dependencies with `uv add`; other modules are pinned by git tag or version, never local paths.
- Environments follow the Gymnasium API (`reset(seed=...)`, `step(action)`), and runs are reproducible from a seed.
- Ultralytics is AGPL: never import it, and never commit or publish its models. Only `get.py` calls
  its tool, in an environment of its own.
- Programs use only what the robot measures, and a detection only once its picture is `seen`.
