import argparse
from pathlib import Path
from urllib.request import urlretrieve

from dotenv import set_key
from huggingface_hub import hf_hub_download
from ultralytics import YOLO

PROJECT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_CHECKPOINTS_DIR = PROJECT_DIR / "checkpoints"
ENV_PATH = PROJECT_DIR / ".env"

OSNET_WEIGHT_SUFFIX = (
    "msmt17_combineall_256x128_amsgrad_ep150_stp60_"
    "lr0.0015_b64_fb10_softmax_labelsmooth_flip_jitter.pth"
)
OSNET_WEIGHT_FILENAMES = {
    "osnet_x0_25": f"osnet_x0_25_{OSNET_WEIGHT_SUFFIX}",
    "osnet_x0_5": f"osnet_x0_5_{OSNET_WEIGHT_SUFFIX}",
    "osnet_x0_75": f"osnet_x0_75_{OSNET_WEIGHT_SUFFIX}",
    "osnet_x1_0": f"osnet_x1_0_{OSNET_WEIGHT_SUFFIX}",
    "osnet_ibn_x1_0": f"osnet_ibn_x1_0_{OSNET_WEIGHT_SUFFIX}",
    "osnet_ain_x1_0": (
        "osnet_ain_x1_0_msmt17_256x128_amsgrad_ep50_"
        "lr0.0015_coslr_b64_fb10_softmax_labsmth_flip_jitter.pth"
    ),
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Download checkpoints for YOLO, OSNet, and MediaPipe."
    )
    parser.add_argument(
        "--checkpoints_dir",
        type=str,
        metavar="DIR",
        default=DEFAULT_CHECKPOINTS_DIR,
        help="Directory to save the downloaded checkpoints.",
    )
    parser.add_argument(
        "--yolo",
        type=str,
        metavar="MODEL_NAME",
        default="yolo26n",
        help="YOLO model name (default: %(default)s).",
    )
    parser.add_argument(
        "--osnet",
        choices=tuple(OSNET_WEIGHT_FILENAMES),
        default="osnet_x0_5",
        help="OSNet model name (default: %(default)s).",
    )
    parser.add_argument(
        "--mediapipe",
        choices=("lite", "full", "heavy"),
        default="full",
        help="MediaPipe variant (default: %(default)s).",
    )
    return parser.parse_args()


def download_checkpoints(
    checkpoints_dir: str | Path,
    yolo_name: str = "yolo26n",
    osnet_name: str = "osnet_x0_5",
    mediapipe_variant: str = "full",
) -> None:
    checkpoints_dir = Path(checkpoints_dir).expanduser().resolve()
    print(f"Checkpoints directory: {checkpoints_dir}")

    # YOLO
    print(f"\nPreparing YOLO ({yolo_name})...")
    yolo_path = checkpoints_dir / "yolo" / f"{yolo_name}.pt"
    yolo_path.parent.mkdir(parents=True, exist_ok=True)
    model = YOLO(yolo_path)
    print(f"YOLO is ready: {yolo_path}")

    # OSNet
    print(f"\nPreparing OSNet ({osnet_name})...")
    osnet_dir = checkpoints_dir / "osnet"
    osnet_dir.mkdir(parents=True, exist_ok=True)
    osnet_path = (osnet_dir / f"{osnet_name}_msmt17.pt").resolve()
    if not osnet_path.is_file():
        downloaded = Path(
            hf_hub_download(
                repo_id="kaiyangzhou/osnet",
                filename=OSNET_WEIGHT_FILENAMES[osnet_name],
                local_dir=osnet_dir,
            )
        )
        downloaded.replace(osnet_path)
    print(f"OSNet is ready: {osnet_path}")

    # MediaPipe
    print(f"\nPreparing MediaPipe ({mediapipe_variant})...")
    model_name = f"pose_landmarker_{mediapipe_variant}"
    mediapipe_path = checkpoints_dir / "mediapipe" / f"{model_name}.task"
    mediapipe_path.parent.mkdir(parents=True, exist_ok=True)
    if not mediapipe_path.is_file():
        partial = mediapipe_path.with_suffix(".part")
        url = (
            "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
            f"{model_name}/float16/1/{model_name}.task"
        )
        urlretrieve(url, partial)
        partial.replace(mediapipe_path)
    print(f"MediaPipe is ready: {mediapipe_path}")

    # Save model paths to the .env file.
    ENV_PATH.touch(exist_ok=True)
    model_paths = {
        "CHECKPOINTS_DIR": checkpoints_dir,
        "YOLO_PATH": yolo_path,
        "OSNET_PATH": osnet_path,
        "MEDIAPIPE_PATH": mediapipe_path,
    }
    for key, path in model_paths.items():
        set_key(
            dotenv_path=ENV_PATH,
            key_to_set=key,
            value_to_set=str(path),
            quote_mode="auto",
        )

    print("\nAll checkpoints are ready.")
    print(f"Model paths saved to {ENV_PATH}")


if __name__ == "__main__":
    args = parse_args()
    download_checkpoints(
        checkpoints_dir=args.checkpoints_dir,
        yolo_name=args.yolo,
        osnet_name=args.osnet,
        mediapipe_variant=args.mediapipe,
    )
