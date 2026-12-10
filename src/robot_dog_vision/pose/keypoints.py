from dataclasses import dataclass

import numpy as np

from robot_dog_vision.utils import Point2D

COCO_POSE_KEYPOINT_NAMES = (
    "nose",
    "left_eye",
    "right_eye",
    "left_ear",
    "right_ear",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
)


@dataclass(frozen=True)
class Keypoint2D:
    name: str
    position_2d: Point2D
    confidence: float


def build_pose_keypoints(
    xy: np.ndarray,
    conf: np.ndarray,
    frame_width: int,
    frame_height: int,
) -> dict[str, Keypoint2D]:
    """Convert one person's (17, 2) xy and (17,) conf arrays into a keypoint dict."""
    keypoints: dict[str, Keypoint2D] = {}
    for name, (u, v), score in zip(COCO_POSE_KEYPOINT_NAMES, xy, conf):
        u_clipped = float(np.clip(u, 0.0, frame_width - 1))
        v_clipped = float(np.clip(v, 0.0, frame_height - 1))
        keypoints[name] = Keypoint2D(
            name=name,
            position_2d=Point2D(u_clipped, v_clipped),
            confidence=float(score),
        )
    return keypoints
