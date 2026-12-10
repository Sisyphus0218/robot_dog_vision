# Robot Dog Vision

A vision pipeline for target-person registration and tracking, pose and 3D position estimation, and robot-dog following control.

## NK pose recognition and SDK integration

See [NK_INTEGRATION.md](NK_INTEGRATION.md) for the complete change inventory,
tested-code provenance, camera/DB3 pose runner, SDK off/dry-run/live commands,
offline verification and the remaining requirements for real-robot following.

## Installation

Clone the repository and enter the project directory.

```Shell
git clone https://github.com/Sisyphus0218/robot_dog_vision.git
cd robot_dog_vision
```

Install the project and its dependencies. Requires Python 3.12+ and [uv](https://docs.astral.sh/uv/getting-started/installation/).

```Shell
uv sync
```

NOTE: The default PyTorch build uses CUDA 12.6 (`cu126`). To use a different [PyTorch build](https://pytorch.org/get-started/locally/), change the PyTorch index URL in `pyproject.toml` before installing.

```TOML
[[tool.uv.index]]
name = "pytorch"
url = "https://download.pytorch.org/whl/cu126" # change the URL
explicit = true
```

## Download Checkpoints

Download the default model checkpoints.

```Shell
uv run python scripts/download_checkpoints.py
```

| Model                          | Purpose                       | Source      |
| ------------------------------ | ----------------------------- | ----------- |
| YOLO26n                        | Person detection and tracking | Ultralytics |
| OSNet x0.5, trained on MSMT17  | Appearance feature extraction | OSNet       |
| MediaPipe Pose Landmarker Full | Pose estimation               | MediaPipe   |

By default, the checkpoints are saved under `checkpoints/`. The checkpoint paths are saved to `.env`, which is used by the package to locate the models.

NOTE: You can choose the model variants and where to save the checkpoints.
For example, download YOLO26s, OSNet x0.25, and MediaPipe Pose Landmarker Lite to `checkpoints/custom`:

```Shell
uv run python scripts/download_checkpoints.py --checkpoints_dir checkpoints/custom --yolo yolo26s --osnet osnet_x0_25 --mediapipe lite
```

## Testing

### Video File

Run the vision pipeline on a color video:

```powershell
uv run python tests/test_video.py `
  --video "PATH_TO_VIDEO" `
  --image-dir "PATH_TO_TARGET_IMAGES" `
  --output-dir "PATH_TO_RESULTS" `
  --device cpu `
  --reid
```

To run without ReID:

```powershell
uv run python tests/test_video.py `
  --video "PATH_TO_VIDEO" `
  --image-dir "PATH_TO_TARGET_IMAGES" `
  --output-dir "PATH_TO_RESULTS" `
  --device cpu `
  --no-reid
```

The annotated video is saved as `visualization.mp4` in the selected results directory. A color video does not provide depth, so detection, tracking, ReID, and pose estimation can be evaluated, but the generated follow command is not valid for 3D control.

