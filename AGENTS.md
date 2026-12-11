# Repository Guidelines

## Project Structure

Python package code lives in `src/robot_dog_vision/`. Python 3.12+ is required.

- `robot_dog_vision.py`: orchestrates detection, target selection, and the selected control mode. `process_frame()` returns only `VelocityCommand`; `target` and `target_position` expose the latest frame's data for visualization.
- `registration.py`: registers a person from reference photos and stores normalized appearance features in memory.
- `model_path.py`: reads checkpoint paths from environment variables.
- `feature/`: OSNet feature extraction and short-/long-term feature memory.
- `tracking/`: YOLO-Pose detection, BoT-SORT tracking, and optional registered-person matching. `TrackedPerson` contains `id`, `bbox`, `pose`, confidence, and appearance features.
- `pose/action_adapter.py`: converts target keypoints, bbox, timestamps, and track ID into the existing action-rule input; returns `VelocityCommand`.
- `pose/nk_actions/`: geometric action rules, continuous-wave detection, static-action confirmation, thresholds, and action-to-velocity mapping. The active recognizer is here.
- `position/`: estimates camera-space target position from keypoints, aligned depth, and camera intrinsics.
- `follow_controller/`: transforms target position to robot coordinates and computes PID velocity commands.
- `source/`: `RGBDFrame`, the frame-source interface, and ordinary color-video input.
- `utils/`: `BBox`, `Point2D`, `Point3D`, and `FPSMeter`.
- `visualization/`: green bbox, skeleton, and a fixed-width status sidebar.

`scripts/download_checkpoints.py` prepares models. `tests/test_video.py` is the configurable video integration runner; `tests/test_pose_integration.py` contains deterministic pose integration checks. Local checkpoints, recordings, and generated artifacts belong in Git-ignored `checkpoints/`, `inputs/`, `outputs/`, or `results/`. Tests are not excluded by the current `.gitignore`.

## Setup and Commands

Run commands from the repository root:

```powershell
uv sync
uv run python scripts/download_checkpoints.py
uv build
```

The configured PyTorch index targets CUDA 12.6 (`cu126`). Both `--device cpu` and `--device cuda` are supported; CUDA requires a compatible GPU environment. Checkpoint setup records `CHECKPOINTS_DIR`, `YOLO_POSE_PATH`, and `OSNET_PATH` in `.env`. Do not commit `.env` or weights.

Run color-video tracking/follow mode:

```powershell
uv run python tests/test_video.py --video inputs/example.mp4 --image-dir inputs/target --output-dir results/follow_demo --device cpu --reid --mode human_follow
```

Run pose recognition without registered-person matching:

```powershell
uv run python tests/test_video.py --video inputs/example.mp4 --image-dir inputs/target --output-dir results/pose_demo --device cpu --no-reid --mode pose_recognition
```

Media paths are examples, not bundled test fixtures. The current runner always registers photos, including with `--no-reid`, so a valid image directory is still required. `--no-reid` selects the highest-confidence tracked person instead of matching the registered identity; OSNet extraction and BoT-SORT tracking still run.

Run deterministic pose checks:

```powershell
uv run python -B -m unittest discover -s tests -p test_pose_integration.py
```

These checks use CPU and synthetic inputs; model checkpoints, recordings, a camera, and the robot SDK are not required. Project dependencies must still be installed.

## Pipeline and Data Contracts

- `ControlMode.HUMAN_FOLLOW` is the default; `POSE_RECOGNITION` is selected explicitly through `--mode` or the constructor. Gestures do not switch modes.
- `follow_human()` and `recognize_pose()` receive `RGBDFrame` and `TrackedPerson | None`. Keep these orchestration methods short and delegate algorithms to their modules.
- Keep both control methods on the same `(rgbd_frame, target) -> VelocityCommand` interface. `process_frame()` selects exactly one branch and returns only its command; do not unpack it as a tuple. Read `vision.target` for bbox/keypoints and `vision.target_position` for visualization.
- Create the action adapter once per vision instance. In pose-recognition mode, preserve temporal state across frames and call it even when no target is available. Follow mode does not run gesture recognition. A change between non-null track IDs resets recognition history; track IDs identify trajectories, not permanent identities.
- Prefer minimal changes to imported `nk_actions` algorithms when integrating them. Keep adapter changes separate from changes to recognition thresholds or behavior.
- Current action mappings: squat -> forward, raise hand -> backward, left/right point -> lateral motion, crossed arms/wave -> zero velocity. See `pose_command_mapper.py` for speeds and validity rules.
- Color images use OpenCV BGR order. Keypoints use source-image pixel coordinates; `BBox` uses xyxy bounds with exclusive right/bottom edges.
- Depth and `Point3D` coordinates use millimeters. Frame timestamps use milliseconds; the action adapter converts them to seconds for temporal rules.
- Position estimation produces camera-space coordinates. Hardware rotation and translation map them into robot coordinates; translation is in millimeters. Use calibrated intrinsics and a correct axis transform for meaningful 3D following. Image-size-based intrinsics are an approximation.
- `VelocityCommand` uses `vx`, `vy` in m/s and `vyaw` in rad/s, plus `valid`. Do not reintroduce `wz` or unused real-velocity feedback parameters. Current PID following computes forward and yaw commands; lateral output is zero.
- Ordinary color videos supply no depth. They can validate detection, tracking, and gestures, but not distance-based 3D following. This branch has no DB3 reader or robot SDK runner.

## Visualization and Timing

The visualizer preserves source-image resolution and appends a 330-pixel sidebar on the right. The returned image and saved video are therefore wider than the input. Both modes share fixed rows for mode, tracking state, mode-specific details, and velocity command status. Missing position is displayed as `N/A`, not zero coordinates. Follow-mode position is labeled in camera coordinates and displayed in meters (x right, y down, z forward). Velocity commands remain in robot coordinates.

`RobotDogVision.target` and `target_position` are latest-frame state, not an accumulated history. `process_frame()` clears them before tracking. Follow mode sets `target_position` from the single position-estimation call; it is `None` in pose-recognition mode or when no usable position is available. The position is in camera coordinates and millimeters; the visualizer converts only the displayed units to meters. Robot-frame conversion stays inside the follow controller.

Read these attributes after processing the same frame. The renderer receives values explicitly and does not reach into the vision pipeline or recompute positions:

```python
command = vision.process_frame(frame)
target = vision.target
visualizer.draw(
    frame_bgr=frame.color_bgr,
    target_bbox=target.bbox if target is not None else None,
    pose=target.pose if target is not None else None,
    tracking_state=vision.target_tracker.state,
    mode=vision.mode.value,
    target_position=vision.target_position,
    action_result=(
        vision.action_adapter.last_result
        if vision.mode is ControlMode.POSE_RECOGNITION
        else None
    ),
    velocity_command=command,
)
```

Use `target_position` consistently in the pipeline, visualizer, tests, and documentation. This is camera-space data even though the attribute name does not encode the frame or units. Keep follow-mode position data and pose-mode action results separate; do not display an old action result while following.

`FPSMeter` measures only the code enclosed by its context manager. The video runner uses the latest 30 processing durations for average FPS and the latest duration for latency; decoding, drawing, and saving are outside that measurement. The video source's FPS determines output playback timing. A completed video run is not an accuracy evaluation.

## Coding Style and Public APIs

Use four-space indentation, PEP 8 spacing, and type annotations for new public interfaces. Use `snake_case` for functions/modules, `PascalCase` for classes, and `UPPER_SNAKE_CASE` for constants. Prefer `pathlib.Path`.

Group imports as standard library, third-party, then project imports. Use relative imports within a subpackage and public subpackage imports across subpackages. Top-level exports are `ControlMode`, `RobotDogVision`, and `register`; import other APIs from their owning subpackages. Keep `__all__` consistent with actual exports.

Use Black-compatible formatting and the Black profile when sorting imports with isort. Neither formatter is currently configured as a project dependency or in `pyproject.toml`; editor settings are personal configuration. Do not reformat imported algorithm files incidentally during unrelated fixes.

## Verification and Changes

Name tests `test_<behavior>.py` and functions `test_<behavior>`. Keep deterministic checks separate from model-, media-, and hardware-dependent runs. For pose changes, cover temporal confirmation, lost targets, ID changes, wave trajectories, and the absence of automatic mode switching. For visualization changes, verify both modes, portrait/landscape inputs, output dimensions, and saved-video decoding. Close frame sources and visualizers in `finally` blocks.

Keep comments accurate about units, coordinate frames, state, and persistence. Review current code before documenting behavior, and distinguish observations from guarantees. No coverage threshold is configured.

Keep commits focused with concise imperative subjects; scoped subjects and emoji are used in history. Pull requests should describe behavior changes, validation commands, required models/devices, and relevant issues. Include preview images or output samples for visualization changes. Never commit recordings or generated output. Keep changes on the requested branch; port only relevant integration modules rather than merging unrelated integration code.
