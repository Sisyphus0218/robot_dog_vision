import math
from dataclasses import dataclass

import numpy as np
from simple_pid import PID

from robot_dog_vision.utils import Point3D

from .robot_velocity import VelocityCommand, VelocityFeedback


@dataclass(frozen=True)
class RobotHardwareConfig:
    camera_to_robot_rotation: np.ndarray
    camera_to_robot_translation_mm: np.ndarray

    max_positive_x_speed_mps: float
    max_negative_x_speed_mps: float
    max_y_speed_mps: float
    max_yaw_rate_radps: float

    max_x_accel_mps2: float
    max_y_accel_mps2: float
    max_yaw_accel_radps2: float


@dataclass
class FollowSettings:
    desired_distance_m: float = 1.0

    x_deadband_m: float = 0.05
    y_deadband_m: float = 0.05
    yaw_deadband_rad: float = 0.03

    timeout_threshold: float = 0.5


class FollowController:
    """Convert camera-frame human position (mm) into a velocity command."""

    def __init__(
        self,
        hardware: RobotHardwareConfig,
        settings: FollowSettings | None = None,
    ) -> None:
        self.hardware = hardware
        self.settings = settings or FollowSettings()

        self.x_pid = PID(
            Kp=-0.8,
            Ki=-0.10,
            Kd=-0.05,
            setpoint=self.settings.desired_distance_m,
            sample_time=None,
            output_limits=(
                -hardware.max_negative_x_speed_mps,
                hardware.max_positive_x_speed_mps,
            ),
            error_map=lambda error: (
                0.0 if abs(error) <= self.settings.x_deadband_m else error
            ),
        )

        self.yaw_pid = PID(
            Kp=-1.2,
            Ki=0.0,
            Kd=0.0,
            setpoint=0.0,
            sample_time=None,
            output_limits=(
                -hardware.max_yaw_rate_radps,
                hardware.max_yaw_rate_radps,
            ),
            error_map=lambda error: (
                0.0 if abs(error) <= self.settings.yaw_deadband_rad else error
            ),
        )

        # Controller state.
        self.last_update_timestamp_ms: float | None = None
        self.last_valid_timestamp_ms: float | None = None  # target is visible
        self.target_missing = False
        self.last_command = np.zeros(3, dtype=np.float64)

    def reset(self) -> None:
        self.last_update_timestamp_ms = None
        self.last_valid_timestamp_ms = None
        self.target_missing = False
        self.last_command.fill(0.0)
        self.x_pid.reset()
        self.yaw_pid.reset()

    def update(
        self,
        camera_space_human_position: Point3D | None,
        velocity_feedback: VelocityFeedback | None,
        timestamp_ms: float,
    ) -> VelocityCommand:
        # Start up.
        if self.last_update_timestamp_ms is None:
            self.last_update_timestamp_ms = timestamp_ms
            if camera_space_human_position is not None:
                self.last_valid_timestamp_ms = timestamp_ms
            return VelocityCommand(vx=0.0, vy=0.0, vyaw=0.0, valid=True)

        # Clock problem
        dt = (timestamp_ms - self.last_update_timestamp_ms) / 1000.0
        if dt < 0.0 or dt >= self.settings.timeout_threshold:
            self.reset()
            self.last_update_timestamp_ms = timestamp_ms
            return VelocityCommand(vx=0.0, vy=0.0, vyaw=0.0, valid=False)
        if dt == 0.0:
            return VelocityCommand(
                vx=float(self.last_command[0]),
                vy=float(self.last_command[1]),
                vyaw=float(self.last_command[2]),
                valid=True,
            )

        self.last_update_timestamp_ms = timestamp_ms

        # Target missing.
        if camera_space_human_position is None:
            self.target_missing = True

            if self.last_valid_timestamp_ms is not None:
                lost_seconds = (timestamp_ms - self.last_valid_timestamp_ms) / 1000.0
                if lost_seconds >= self.settings.timeout_threshold:
                    self.x_pid.reset()
                    self.yaw_pid.reset()

            return self.limit_command(0.0, 0.0, 0.0, dt)

        if self.target_missing or self.last_valid_timestamp_ms is None:
            preserve_integral = False
            if self.last_valid_timestamp_ms is not None:
                lost_seconds = (timestamp_ms - self.last_valid_timestamp_ms) / 1000.0
                preserve_integral = lost_seconds < self.settings.timeout_threshold
            for pid in (self.x_pid, self.yaw_pid):
                integral = pid.components[1] if preserve_integral else 0.0
                pid.set_auto_mode(False)
                pid.set_auto_mode(True, last_output=integral)

        self.target_missing = False
        self.last_valid_timestamp_ms = timestamp_ms

        # Estimate human position in robot frame.
        robot_space_human_position = camera_space_human_position.transform(
            self.hardware.camera_to_robot_rotation,
            self.hardware.camera_to_robot_translation_mm,
        )

        human_position = (
            np.asarray(
                [robot_space_human_position.x, robot_space_human_position.y],
                dtype=np.float64,
            )
            / 1000.0
        )

        x, y = human_position[:2]

        # Calculate velocity command.
        distance = math.hypot(x, y)
        heading = math.atan2(y, x)

        vx = vy = vyaw = 0.0
        vx = self.x_pid(distance, dt=dt)
        vyaw = self.yaw_pid(heading, dt=dt)

        return self.limit_command(vx, vy, vyaw, dt)

    def limit_command(
        self,
        vx: float,
        vy: float,
        vyaw: float,
        dt: float,
    ) -> VelocityCommand:
        target = np.array([vx, vy, vyaw], dtype=np.float64)
        max_change = np.array(
            [
                self.hardware.max_x_accel_mps2 * dt,
                self.hardware.max_y_accel_mps2 * dt,
                self.hardware.max_yaw_accel_radps2 * dt,
            ]
        )
        self.last_command += np.clip(
            target - self.last_command, -max_change, max_change
        )
        return VelocityCommand(
            vx=float(self.last_command[0]),
            vy=float(self.last_command[1]),
            vyaw=float(self.last_command[2]),
            valid=True,
        )
