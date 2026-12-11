# Repository Guidelines

## Project Structure & Module Organization

Package code lives in `src/robot_dog_vision/`. The main pipeline is `robot_dog_vision.py`; target registration and checkpoint configuration are in `registration.py` and `model_path.py`. Focused subpackages cover frame acquisition (`source/`), tracking (`tracking/`), appearance features (`feature/`), pose and position estimation (`pose/`, `position/`), follow control (`follow_controller/`), geometry (`utils/`), and rendering (`visualization/`). Expose reusable public APIs through each subpackage's `__init__.py`.

`scripts/download_checkpoints.py` downloads model weights. Local recordings, checkpoints, and generated artifacts belong in `inputs/`, `checkpoints/`, `outputs/`, and `results/`, which Git ignores. The existing integration runner is `tests/test_video.py`.

## Build, Test, and Development Commands

- `uv sync` installs dependencies for Python 3.12+. The configured PyTorch index targets CUDA 12.6 (`cu126`).
- `uv run python scripts/download_checkpoints.py` downloads YOLO-Pose and OSNet checkpoints and records their paths in `.env`.
- `uv build` builds wheel and source distributions using Hatchling.
- `uv run python tests/test_video.py --video inputs/example.mp4 --image-dir inputs/target --output-dir outputs/demo --device cpu --reid` runs the offline video pipeline. Use `--no-reid` to select a tracked person without appearance matching.

## Coding Style & Naming Conventions

Use four-space indentation, PEP 8 spacing, and type annotations for public interfaces. Use `snake_case` for modules, functions, and variables; `PascalCase` for classes and enums; and `UPPER_SNAKE_CASE` for constants. Group imports as standard library, third-party, then local package imports. Prefer `pathlib.Path` and keep hardware acquisition behind source interfaces. No formatter or linter is configured.

## Testing Guidelines

No unit-test framework or coverage threshold is configured. Name tests `test_<behavior>.py` and functions `test_<behavior>`. Separate deterministic unit tests from model-, media-, and hardware-dependent integration checks. Document required checkpoints and devices, use configurable media paths, and close frame sources and visualizers in `finally` blocks. The current `.gitignore` excludes `/tests`; explicitly review tracking when adding tests.

## Commit & Pull Request Guidelines

Recent history uses imperative, scoped subjects such as `feat(pose): replace MediaPipe with YOLO-Pose`, sometimes prefixed with emoji. Keep commits focused. Pull requests should describe behavior changes, list validation commands, identify required hardware/models, and link relevant issues. Include screenshots or output samples for rendering changes. Never commit `.env`, model weights, recordings, or generated results.