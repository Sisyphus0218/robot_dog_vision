from pathlib import Path

import cv2
import numpy as np
from dotenv import load_dotenv
from ultralytics import YOLO

from robot_dog_vision.feature import FeatureExtractor, FeatureMemory
from robot_dog_vision.model_path import load_model_path


def register(
    image_dir: str | Path,
    output_dir: str | Path,
    device: str = "cuda",
) -> FeatureMemory:
    """Register a person from reference photos and return their feature memory.

    Use photos of the same person, preferably alone. For each image in
    ``image_dir``, crop the person detection with the highest confidence and
    save it to ``output_dir/crops``. Skip images with no valid person crop.

    Store the extracted features in the returned memory's long-term store.
    Raise ``RuntimeError`` if no valid crops are produced.
    """

    image_dir = Path(image_dir)
    if not image_dir.is_dir():
        raise NotADirectoryError(f"Image directory does not exist: {image_dir}")

    load_dotenv()

    # ---------- Detect Target ----------
    yolo_pose_path = load_model_path("YOLO_POSE_PATH")
    target_detector = YOLO(yolo_pose_path)
    predict_kwargs = {
        "source": str(image_dir),
        "classes": [0],  # Class 0 in COCO is person.
        "conf": 0.5,
        "device": device,
        "verbose": False,
    }
    results = target_detector.predict(**predict_kwargs)

    # ---------- Crop Target ----------
    crops_dir = Path(output_dir) / "crops"
    crops_dir.mkdir(parents=True, exist_ok=True)

    crops: list[np.ndarray] = []
    for result in results:  # Iterate over per-image detection results.
        if result.boxes is None or len(result.boxes) == 0:
            print(f"Skipped {Path(result.path).name}: No person detected.")
            continue

        # Find the person with the highest confidence score.
        target_index = int(result.boxes.conf.argmax())
        box = result.boxes.xyxy[target_index].cpu().numpy()

        # Crop the detected person and save it to crops_dir.
        image = result.orig_img  # BGR image.
        height, width = image.shape[:2]

        x1, y1, x2, y2 = np.rint(box).astype(int)
        x1 = int(np.clip(x1, 0, width))
        y1 = int(np.clip(y1, 0, height))
        x2 = int(np.clip(x2, 0, width))
        y2 = int(np.clip(y2, 0, height))
        if x2 <= x1 or y2 <= y1:
            continue

        crop = image[y1:y2, x1:x2].copy()  # BGR crop.

        crop_path = crops_dir / Path(result.path).name
        if not cv2.imwrite(str(crop_path), crop):
            raise RuntimeError(f"Failed to save cropped image: {crop_path}")

        crops.append(crop)

    if not crops:
        raise RuntimeError(f"Registration failed. No persons detected in {image_dir}.")

    # ---------- Extract Features ----------
    osnet_path = load_model_path("OSNET_PATH")
    feature_extractor = FeatureExtractor(
        model_path=osnet_path,
        feature_dim=512,
        device=device,
    )
    features = feature_extractor.extract_features(crops)

    # ---------- Save Features ----------
    target_feature_memory = FeatureMemory(
        feature_dim=512,
        short_term_capacity=100,
        long_term_capacity=500,
        device=device,
    )
    target_feature_memory.add_long_term_memory(features)

    print("Registration successful.")

    return target_feature_memory
