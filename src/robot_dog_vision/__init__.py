from .follow_controller import (
    FollowSettings,
    RobotHardwareConfig,
    VelocityCommand,
    VelocityFeedback,
)
from .source import FrameSource, RGBDFrame

__all__ = [
    "ControlMode",
    "FollowSettings",
    "FrameSource",
    "RGBDFrame",
    "RobotDogVision",
    "RobotHardwareConfig",
    "VelocityCommand",
    "VelocityFeedback",
    "register",
]


def __getattr__(name):
    # CLI help and SDK dry-run utilities do not require vision model dependencies.
    if name == "register":
        from .registration import register
        return register
    if name in {"ControlMode", "RobotDogVision"}:
        from .robot_dog_vision import ControlMode, RobotDogVision
        return {"ControlMode": ControlMode, "RobotDogVision": RobotDogVision}[name]
    raise AttributeError(name)
