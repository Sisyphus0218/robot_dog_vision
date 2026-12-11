"""将独立姿势识别结果映射为平面速度命令。"""


# Squat: provisional forward speed in m/s.
FORWARD_SPEED_MPS = 0.20
# 单手举起对应后退速度绝对值，单位 m/s。
BACKWARD_SPEED_MPS = 0.20
# 左右指向对应横向速度绝对值，单位 m/s。
LATERAL_SPEED_MPS = 0.15
# 低于该置信度时不输出有效运动命令。
COMMAND_CONFIDENCE_THRESHOLD = 0.55
ZERO_VELOCITY = [0.0, 0.0, 0.0]


def map_pose_to_velocity(pose_result):
    """功能：将稳定姿势类别转换为本模块的平面速度输出。

    输入：pose_result 为 PoseRecognizer 输出，包含姿势类别和置信度。
    输出：包含 velocity_command、vx、vy、vyaw、valid 和 reason 的字典。
    """
    label = pose_result.get("stable_label", pose_result.get("label", "unknown"))
    confidence = float(pose_result.get("confidence", 0.0))
    if confidence < COMMAND_CONFIDENCE_THRESHOLD:
        return _command(ZERO_VELOCITY, False, "low_confidence")

    mappings = {
        "arms_cross": (ZERO_VELOCITY, True, "arms_cross_to_stop_and_exit_follow"),
        "raise_hand": ([-BACKWARD_SPEED_MPS, 0.0, 0.0], True, "raise_hand_to_backward"),
        "point_left": ([0.0, LATERAL_SPEED_MPS, 0.0], True, "point_left_to_left"),
        "point_right": ([0.0, -LATERAL_SPEED_MPS, 0.0], True, "point_right_to_right"),
        # Wave requests a mode toggle; the caller handles mode changes.
        "wave": (ZERO_VELOCITY, True, "wave_to_toggle_mode"),
        "squat": ([FORWARD_SPEED_MPS, 0.0, 0.0], True, "squat_to_forward"),
    }
    velocity, valid, reason = mappings.get(
        label, (ZERO_VELOCITY, False, "unknown_to_safe_stop")
    )
    return _command(velocity, valid, reason)


def _command(velocity, valid, reason):
    vx, vy, vyaw = [float(value) for value in velocity]
    return {
        "velocity_command": [vx, vy, vyaw],
        "vx": vx,
        "vy": vy,
        "vyaw": vyaw,
        "valid": bool(valid),
        "reason": reason,
        "source": "pose_test",
    }

