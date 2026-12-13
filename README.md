# Robot Dog Vision

A vision pipeline for target-person registration and tracking, pose and 3D position estimation, and robot-dog following control.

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

| Model                         | Purpose                                       | Source      |
| ----------------------------- | --------------------------------------------- | ----------- |
| YOLO26n-pose                  | Person detection and pose estimation          | Ultralytics |
| OSNet x0.5, trained on MSMT17 | Appearance feature extraction (BoxMOT & ReID) | OSNet       |

By default, the checkpoints are saved under `checkpoints/`. The checkpoint paths are saved to `.env`, which is used by the package to locate the models.

NOTE: You can choose the model variants and where to save the checkpoints.
For example, download YOLO26s-pose and OSNet x0.25 to `checkpoints/custom`:

```Shell
uv run python scripts/download_checkpoints.py --checkpoints_dir checkpoints/custom --yolo-pose yolo26s-pose --osnet osnet_x0_25
```

## Testing

### Video File

Person following:

```Shell
uv run python tests/test_video.py --video "PATH_TO_VIDEO" --image-dir "PATH_TO_TARGET_IMAGES" --output-dir "PATH_TO_RESULTS" --mode human_follow
```

Gesture recognition:

```Shell
uv run python tests/test_video.py --video "PATH_TO_VIDEO" --image-dir "PATH_TO_TARGET_IMAGES" --output-dir "PATH_TO_RESULTS" --mode pose_recognition
```

Without registered-person matching, reference photos can be omitted:

```Shell
uv run python tests/test_video.py --video "PATH_TO_VIDEO" --output-dir "PATH_TO_RESULTS" --no-reid --mode pose_recognition
```


Run `uv run python tests/test_video.py --help` for all available options.

The annotated video is saved as `visualization.mp4` in the selected results directory. A color video does not provide depth, so detection, tracking, ReID, and pose estimation can be evaluated, but the generated follow command is not valid for 3D control.
