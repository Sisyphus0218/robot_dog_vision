"""独立姿态测试结果可视化。"""

import cv2


DRAW_VISIBILITY_THRESHOLD = 0.45
TEXT_MIN_SCALE = 0.42
TEXT_MAX_SCALE = 0.85
SKELETON_CONNECTIONS = (
    ("left_shoulder", "right_shoulder"),
    ("left_shoulder", "left_elbow"),
    ("left_elbow", "left_wrist"),
    ("right_shoulder", "right_elbow"),
    ("right_elbow", "right_wrist"),
    ("left_shoulder", "left_hip"),
    ("right_shoulder", "right_hip"),
    ("left_hip", "right_hip"),
    ("left_hip", "left_knee"),
    ("left_knee", "left_ankle"),
    ("right_hip", "right_knee"),
    ("right_knee", "right_ankle"),
)


def draw_pose_result(frame, pose_result, result, command, processing_fps=0.0):
    """功能：在图像上绘制骨架、动作、速度命令和处理 FPS。

    输入：frame 为 BGR 图像；pose_result 为关键点；result 为识别结果；
        command 为速度输出；processing_fps 为当前帧推理 FPS。
    输出：绘制后的图像副本。
    """
    output = frame.copy()
    points = {
        point["name"]: point
        for point in pose_result.get("keypoints", [])
        if point.get("visibility", 0.0) >= DRAW_VISIBILITY_THRESHOLD
    }
    for start_name, end_name in SKELETON_CONNECTIONS:
        start, end = points.get(start_name), points.get(end_name)
        if start is not None and end is not None:
            cv2.line(output, _xy(start), _xy(end), (0, 210, 0), 2, cv2.LINE_AA)
    for point in points.values():
        cv2.circle(output, _xy(point), 3, (255, 80, 20), -1, cv2.LINE_AA)

    height, width = output.shape[:2]
    scale = max(TEXT_MIN_SCALE, min(TEXT_MAX_SCALE, min(width, height) / 720.0))
    position = result.get("position_camera_mm")
    position_text = (
        "position camera (m): X={:+.2f} Y={:+.2f} Z={:.2f}".format(
            position["x"] / 1000.0, position["y"] / 1000.0, position["z"] / 1000.0,
        ) if position is not None else "position camera (m): N/A"
    )
    lines = (
        f"{result.get('label', 'unknown')}  conf={result.get('confidence', 0.0):.2f}",
        f"raw={result.get('raw_label', 'unknown')}  FPS={processing_fps:.1f}",
        f"mode={result.get('mode', 'unknown')}",
        position_text,
        "velocity=[{:+.2f}, {:+.2f}, {:+.2f}] valid={}".format(
            command.get("vx", 0.0),
            command.get("vy", 0.0),
            command.get("vyaw", 0.0),
            int(command.get("valid", False)),
        ),
    )
    y = max(22, int(34 * scale))
    for line in lines:
        cv2.putText(output, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1, cv2.LINE_AA)
        y += max(22, int(34 * scale))
    return output


def _xy(point):
    return int(round(point["x"])), int(round(point["y"]))
