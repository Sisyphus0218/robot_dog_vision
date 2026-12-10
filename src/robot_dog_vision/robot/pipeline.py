"""Keep the tested runner interface while using the upstream visual pipeline."""

import time
from dataclasses import asdict

import numpy as np

from robot_dog_vision.follow_controller import RobotHardwareConfig
from robot_dog_vision.registration import register
from robot_dog_vision.feature import FeatureMemory
from robot_dog_vision.robot_dog_vision import ControlMode, RobotDogVision
from robot_dog_vision.source import RGBDFrame


class RobotPosePipeline:
    def __init__(self, *, device="cpu", image_dir=None, output_dir=None,
                 enable_static_hold=True):
        memory = (
            register(image_dir=image_dir, output_dir=output_dir, device=device)
            if image_dir else FeatureMemory(512, 100, 500, device=device)
        )
        # Pose commands do not use camera extrinsics or the follow controller.
        hardware = RobotHardwareConfig(
            camera_to_robot_rotation=np.eye(3),
            camera_to_robot_translation_mm=np.zeros(3),
            max_positive_x_speed_mps=0.20, max_negative_x_speed_mps=0.20,
            max_y_speed_mps=0.15, max_yaw_rate_radps=0.30,
            max_x_accel_mps2=1.0, max_y_accel_mps2=1.0, max_yaw_accel_radps2=1.0,
        )
        self.vision = RobotDogVision(
            memory, hardware, mode=ControlMode.POSE_RECOGNITION, device=device,
            enable_reid=bool(image_dir), enable_static_hold=enable_static_hold,
        )

    def process_frame(self, frame, frame_index=0, timestamp=0.0,
                      depth_mm=None, intrinsics=None):
        start = time.perf_counter()
        if intrinsics is not None:
            self.vision.position_estimator.intrinsics = intrinsics
        packet = RGBDFrame(frame, depth_mm, frame_index, timestamp * 1000.0)
        bbox, pose, command = self.vision.process_frame(packet)
        position = self.vision.position_estimator.estimate(depth_mm, pose)
        adapter = self.vision.action_adapter
        return {
            "pose_result": adapter.last_input,
            "result": {
                **adapter.last_result,
                "mode": self.vision.mode.value,
                "position_camera_mm": None if position is None else asdict(position),
            },
            "command": asdict(command),
            "timing": {"total_ms": (time.perf_counter() - start) * 1000.0},
        }

    def close(self):
        self.vision.close()
