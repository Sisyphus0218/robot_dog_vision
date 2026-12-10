from enum import Enum

import numpy as np
from dotenv import load_dotenv

from robot_dog_vision.feature import FeatureExtractor, FeatureMemory
from robot_dog_vision.follow_controller import (
    FollowController,
    RobotHardwareConfig,
    VelocityCommand,
    VelocityFeedback,
)
from robot_dog_vision.model_path import load_model_path
from robot_dog_vision.pose import Keypoint2D
from robot_dog_vision.pose.action_adapter import ActionAdapter
from robot_dog_vision.position import PositionEstimator
from robot_dog_vision.source import RGBDFrame
from robot_dog_vision.tracking import PersonTracker, TargetTracker


class ControlMode(Enum):
    HUMAN_FOLLOW = "human_follow"
    POSE_RECOGNITION = "pose_recognition"


class RobotDogVision:
    def __init__(
        self,
        target_feature_memory: FeatureMemory,
        hardware: RobotHardwareConfig,
        intrinsics: np.ndarray | None = None,
        mode: ControlMode = ControlMode.HUMAN_FOLLOW,
        device: str = "cuda",
        enable_reid: bool = True,
        enable_static_hold: bool = True,
    ) -> None:
        load_dotenv()
        yolo_pose_path = load_model_path("YOLO_POSE_PATH")
        osnet_path = load_model_path("OSNET_PATH")

        feature_dim = target_feature_memory.feature_dim
        feature_extractor = FeatureExtractor(
            model_path=osnet_path,
            feature_dim=feature_dim,
            device=device,
        )

        self.person_tracker = PersonTracker(
            detector_path=yolo_pose_path,
            feature_extractor=feature_extractor,
            device=device,
        )
        self.target_tracker = TargetTracker(
            target_feature_memory=target_feature_memory,
            config=None,
            enable_reid=enable_reid,
        )

        self.position_estimator = PositionEstimator(intrinsics=intrinsics)
        self.follow_controller = FollowController(hardware=hardware)

        self.mode = mode
        self.action_adapter = ActionAdapter(enable_static_hold=enable_static_hold)

    def process_frame(
        self,
        rgbd_frame: RGBDFrame,
        velocity_feedback: VelocityFeedback | None = None,
    ):
        persons = self.person_tracker.track(rgbd_frame.color_bgr)
        target = self.target_tracker.track(persons, rgbd_frame.frame_index)
        bbox = target.bbox if target is not None else None
        pose = target.pose if target is not None else None

        # Recognize gestures in both modes.
        pose_command = self.recognize_pose(
            rgbd_frame=rgbd_frame,
            pose=pose,
            target_bbox=bbox,
        )
        action = self.action_adapter.last_result
        label = action.get("stable_label", action.get("label", "unknown"))

        previous_mode = self.mode
        if pose_command.valid:
            if label == "wave":
                self.mode = ControlMode.HUMAN_FOLLOW
            elif label == "arms_cross":
                self.mode = ControlMode.POSE_RECOGNITION

        if self.mode is not previous_mode:
            self.follow_controller.reset()
            velocity_command = VelocityCommand(
                vx=0.0, vy=0.0, wz=0.0, valid=True
            )
        elif self.mode is ControlMode.HUMAN_FOLLOW:
            velocity_command = self.follow_human(
                rgbd_frame=rgbd_frame,
                pose=pose,
                velocity_feedback=velocity_feedback,
            )
        elif self.mode is ControlMode.POSE_RECOGNITION:
            velocity_command = pose_command
        else:
            raise ValueError(f"Unknown control mode: {self.mode}")

        return bbox, pose, velocity_command

    def follow_human(
        self,
        rgbd_frame: RGBDFrame,
        pose: dict[str, Keypoint2D] | None,
        velocity_feedback: VelocityFeedback | None,
    ) -> VelocityCommand:
        position = self.position_estimator.estimate(rgbd_frame.depth_mm, pose)
        velocity_command = self.follow_controller.update(
            position,
            velocity_feedback,
            rgbd_frame.timestamp_ms,
        )
        return velocity_command

    def recognize_pose(
        self,
        rgbd_frame: RGBDFrame,
        pose: dict[str, Keypoint2D] | None,
        target_bbox=None,
    ) -> VelocityCommand:
        return self.action_adapter.update(
            rgbd_frame, pose, target_bbox, self.target_tracker.target_id
        )

    def close(self) -> None:
        # The upstream YOLO-Pose pipeline has no MediaPipe resource to close.
        pass
