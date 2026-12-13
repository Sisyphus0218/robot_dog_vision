# Repository Guidelines

## Project Structure

`src/robot_dog_vision/robot_dog_vision.py` coordinates the pipeline. Keep algorithms in their owning subpackages.

- `source/` reads frames. `registration.py`, `feature/`, and `tracking/` register and track the target person.
- `pose/` recognizes gestures. `position/` estimates 3D location, and `follow_controller/` computes velocity commands.
- `visualization/` renders overlays and the status sidebar.

Keep local media in `inputs/` and generated files in `outputs/` or `results/`. Leave these directories, `checkpoints/`, and `.env` out of Git.

## Setup and Build

Run these commands from the repository root with Python 3.12+ and uv.

- `uv sync` installs the package and dependencies. The configured PyTorch index targets CUDA 12.6.
- `uv run python scripts/download_checkpoints.py` downloads YOLO-Pose and OSNet weights into `checkpoints/` and records their paths in `.env`.
- `uv build` creates a source distribution and wheel in `dist/`.

## Coding Style and Naming

Use four spaces, PEP 8 spacing, and type annotations for public interfaces. Use `snake_case` for modules and functions, `PascalCase` for classes, and `UPPER_SNAKE_CASE` for constants. Prefer `pathlib.Path` and Black-compatible formatting. The project configures no formatter or linter.

Keep `process_frame()` returning a single `VelocityCommand`. Read `vision.target` and `vision.target_position` after processing each frame. Preserve OpenCV BGR order, millisecond timestamps, and millimeter units for depth and camera-space positions.

## Testing

`tests/test_video.py` is a standalone integration runner. Supply your own single-person video for this CPU example.

```powershell
uv run python tests/test_video.py --video inputs/example.mp4 --output-dir results/pose --device cpu --no-reid --mode pose_recognition
```

Inspect `results/pose/visualization.mp4` for tracking and gesture accuracy. To test target matching in follow mode, replace `--no-reid --mode pose_recognition` with `--image-dir inputs/target --mode human_follow` and supply reference photos. Color video lacks the depth needed to validate 3D following.

Name new test files `test_<behavior>.py` and functions `test_<behavior>`. Keep deterministic checks separate from media-dependent runs. No automated test framework or coverage threshold is configured.

## Commits and Pull Requests

Follow the common commit pattern of an emoji, type, scope, and imperative subject, such as `✨ feat(pose): add wave detection`. Keep commits focused.

Describe the behavior change, link relevant issues, and list validation commands, models, devices, and results. Include a preview image for visualization changes.
