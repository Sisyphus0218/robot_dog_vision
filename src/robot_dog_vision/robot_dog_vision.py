from enum import Enum

import numpy as np
from dotenv import load_dotenv

from robot_dog_vision.feature import FeatureExtractor, FeatureMemory
from robot_dog_vision.follow_controller import (
    FollowController,
    FollowSettings,
    RobotHardwareConfig,
    VelocityCommand,
)
from robot_dog_vision.model_path import load_model_path
from robot_dog_vision.pose.action_adapter import ActionAdapter
from robot_dog_vision.position import PositionEstimator
from robot_dog_vision.source import RGBDFrame
from robot_dog_vision.tracking import PersonTracker, TargetTracker, TrackedPerson
from robot_dog_vision.utils import Point3D


class ControlMode(Enum):
    HUMAN_FOLLOW = "human_follow"
    POSE_RECOGNITION = "pose_recognition"


class RobotDogVision:
    def __init__(
        self,
        *,
        target_feature_memory: FeatureMemory,
        hardware: RobotHardwareConfig,
        intrinsics: np.ndarray | None = None,
        enable_reid: bool = True,
        mode: ControlMode = ControlMode.HUMAN_FOLLOW,
        follow_settings: FollowSettings | None = None,
        device: str = "cuda",
    ) -> None:
        load_dotenv()
        yolo_pose_path = load_model_path("YOLO_POSE_PATH")
        osnet_path = load_model_path("OSNET_PATH")

        feature_extractor = FeatureExtractor(
            model_path=osnet_path,
            feature_dim=target_feature_memory.feature_dim,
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
        self.follow_controller = FollowController(
            hardware=hardware,
            settings=follow_settings,
        )
        self.action_adapter = ActionAdapter()

        self.mode = mode
        self.device = device
        self.target: TrackedPerson | None = None
        self.target_position: Point3D | None = None  # camera space, mm

    def process_frame(self, rgbd_frame: RGBDFrame) -> VelocityCommand:
        self.target = None
        self.target_position = None

        persons = self.person_tracker.track(rgbd_frame.color_bgr)
        self.target = self.target_tracker.track(persons, rgbd_frame.frame_index)

        if self.mode is ControlMode.HUMAN_FOLLOW:
            velocity_command = self.follow_human(
                rgbd_frame=rgbd_frame,
                target=self.target,
            )
        elif self.mode is ControlMode.POSE_RECOGNITION:
            velocity_command = self.recognize_pose(
                rgbd_frame=rgbd_frame,
                target=self.target,
            )
        else:
            raise ValueError(f"Unknown control mode: {self.mode}")

        return velocity_command

    def follow_human(
        self,
        rgbd_frame: RGBDFrame,
        target: TrackedPerson | None,
    ) -> VelocityCommand:
        pose = target.pose if target is not None else None

        self.target_position = self.position_estimator.estimate(
            rgbd_frame.depth_mm,
            pose,
        )
        velocity_command = self.follow_controller.update(
            self.target_position,
            rgbd_frame.timestamp_ms,
        )

        return velocity_command

    def recognize_pose(
        self,
        rgbd_frame: RGBDFrame,
        target: TrackedPerson | None,
    ) -> VelocityCommand:
        pose = target.pose if target is not None else None
        bbox = target.bbox if target is not None else None
        track_id = target.id if target is not None else None

        velocity_command = self.action_adapter.update(
            frame=rgbd_frame,
            pose=pose,
            bbox=bbox,
            track_id=track_id,
        )

        return velocity_command
