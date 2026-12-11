from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from robot_dog_vision.follow_controller import VelocityCommand
from robot_dog_vision.pose import Keypoint2D
from robot_dog_vision.utils import BBox, Point3D

SIDEBAR_WIDTH = 330

POSE_CONNECTIONS = (
    ("left_ear", "left_eye"),
    ("left_eye", "nose"),
    ("nose", "right_eye"),
    ("right_eye", "right_ear"),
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


class VisionVisualizer:
    def __init__(
        self,
        output_path: str | Path | None = None,
        fps: float = 30.0,
        window_name: str = "Robot Dog Vision",
        confidence_threshold: float = 0.5,
    ) -> None:
        if fps <= 0:
            raise ValueError("fps must be positive")
        if not 0.0 <= confidence_threshold <= 1.0:
            raise ValueError("confidence_threshold must be between 0 and 1")

        self.output_path = Path(output_path) if output_path is not None else None
        self.fps = float(fps)
        self.window_name = window_name
        self.confidence_threshold = confidence_threshold
        self.current_frame: np.ndarray | None = None
        self._video_writer: cv2.VideoWriter | None = None
        self._window_open = False

    def draw(
        self,
        frame_bgr: np.ndarray,
        target_bbox: BBox | None,
        pose: dict[str, Keypoint2D] | None,
        tracking_state: str | None = None,
        *,
        mode: str | None = None,
        target_position: Point3D | None = None,
        action_result: dict | None = None,
        velocity_command: VelocityCommand | None = None,
    ) -> np.ndarray:
        """Draw geometry at source resolution and append a fixed-width status sidebar.

        The returned image is SIDEBAR_WIDTH pixels wider than the input, with
        the same height. show() and save() use this combined image.
        """
        if frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3:
            raise ValueError("frame_bgr must have shape (height, width, 3)")

        frame = frame_bgr.copy()
        if target_bbox is not None:
            cv2.rectangle(
                frame,
                (target_bbox.x1, target_bbox.y1),
                (target_bbox.x2, target_bbox.y2),
                (0, 255, 0),
                3,
            )

        if pose is not None:
            self._draw_pose(frame, pose)

        sidebar = np.full((frame.shape[0], SIDEBAR_WIDTH, 3), 22, dtype=frame.dtype)
        self._draw_status(
            sidebar,
            tracking_state,
            mode,
            target_position,
            action_result,
            velocity_command,
        )

        # Keep every source pixel and all geometry in their original coordinates.
        combined = np.concatenate((frame, sidebar), axis=1)
        self.current_frame = combined
        return combined

    def _draw_status(
        self,
        frame: np.ndarray,
        tracking_state: str | None,
        mode: str | None,
        target_position: Point3D | None,
        action_result: dict | None,
        velocity_command: VelocityCommand | None,
    ) -> None:
        """Use fixed rows for mode details and commands in both control modes."""
        if all(
            value is None
            for value in (
                tracking_state,
                mode,
                target_position,
                action_result,
                velocity_command,
            )
        ):
            return
        mode_names = {
            "human_follow": "Human follow",
            "pose_recognition": "Pose recognition",
        }
        lines = [
            f"Mode: {mode_names.get(mode, mode or 'N/A')}",
            f"Tracking: {tracking_state or 'N/A'}",
            "",
        ]
        if mode == "pose_recognition" or (mode is None and action_result is not None):
            labels = {
                "unknown": "Unknown",
                "raise_hand": "Raise hand",
                "arms_cross": "Arms crossed",
                "point_left": "Point left",
                "point_right": "Point right",
                "squat": "Squat",
                "wave": "Wave",
            }
            result = action_result or {}
            label = result.get("stable_label", result.get("label", "unknown"))
            score = (
                f"{result.get('confidence', 0.0):.2f}" if label != "unknown" else "N/A"
            )
            raw_label = result.get("raw_label", "unknown")
            candidate = (
                labels.get(raw_label, raw_label)
                if raw_label != "unknown" and raw_label != label
                else "--"
            )
            detail = ""
            if result.get("reason") == "pending_static_action":
                detail = (
                    f"Hold: {result.get('pending_seconds', 0.0):.2f}/"
                    f"{result.get('required_hold_seconds', 0.3):.2f} s"
                )
            elif result.get("reason") == "stable_static_gap_tolerance":
                detail = "Holding last action briefly"
            lines.extend(
                [
                    f"Action: {labels.get(label, label)}",
                    f"Score: {score}",
                    f"Candidate: {candidate}",
                    detail,
                ]
            )
        else:
            lines.append("Position [camera, m]")
            if target_position is None:
                lines.extend(["N/A", "", ""])
            else:
                lines.extend(
                    [
                        f"x: {target_position.x / 1000.0:+.2f}",
                        f"y: {target_position.y / 1000.0:+.2f}",
                        f"z: {target_position.z / 1000.0:+.2f}",
                    ]
                )
        lines.extend(["", "Command"])
        if velocity_command is None:
            lines.extend(["vx: N/A  vy: N/A", "vyaw: N/A", "Status: N/A"])
        else:
            lines.extend(
                [
                    f"vx: {velocity_command.vx:+.2f}  vy: {velocity_command.vy:+.2f} m/s",
                    f"vyaw: {velocity_command.vyaw:+.2f} rad/s",
                    f"Status: {'Valid' if velocity_command.valid else 'Invalid'}",
                ]
            )

        font = cv2.FONT_HERSHEY_SIMPLEX
        padding = 10
        margin = min(10, frame.shape[1] // 20, frame.shape[0] // 20)
        panel_width = min(310, frame.shape[1] - 2 * margin)
        panel_height = min(282, frame.shape[0] - 2 * margin)
        line_height = panel_height / len(lines)
        scale = min(0.48, line_height / 44)
        text_width = max(cv2.getTextSize(line, font, scale, 1)[0][0] for line in lines)
        scale *= min(1.0, max(1, panel_width - 2 * padding) / max(1, text_width))
        x = frame.shape[1] - panel_width - margin
        cv2.rectangle(
            frame,
            (x, margin),
            (x + panel_width, margin + panel_height),
            (30, 30, 30),
            -1,
        )
        for index, line in enumerate(lines):
            color = (180, 210, 255) if index in (0, 8) else (245, 245, 245)
            cv2.putText(
                frame,
                line,
                (x + padding, int(margin + (index + 0.75) * line_height)),
                font,
                scale,
                color,
                1,
                cv2.LINE_AA,
            )

    def _draw_pose(
        self,
        frame: np.ndarray,
        pose: dict[str, Keypoint2D],
    ) -> None:
        for first_name, second_name in POSE_CONNECTIONS:
            first = pose.get(first_name)
            second = pose.get(second_name)
            if not self._is_visible(first) or not self._is_visible(second):
                continue
            cv2.line(
                frame,
                self._point(first),
                self._point(second),
                (255, 255, 0),
                2,
                cv2.LINE_AA,
            )

        for keypoint in pose.values():
            if self._is_visible(keypoint):
                cv2.circle(
                    frame,
                    self._point(keypoint),
                    4,
                    (0, 0, 255),
                    -1,
                    cv2.LINE_AA,
                )

    def _is_visible(self, keypoint: Keypoint2D | None) -> bool:
        return keypoint is not None and keypoint.confidence >= self.confidence_threshold

    @staticmethod
    def _point(keypoint: Keypoint2D) -> tuple[int, int]:
        return (
            int(round(keypoint.position_2d.u)),
            int(round(keypoint.position_2d.v)),
        )

    def show(self, delay_ms: int = 1) -> bool:
        frame = self._require_current_frame()
        cv2.imshow(self.window_name, frame)
        self._window_open = True
        key = cv2.waitKey(delay_ms) & 0xFF
        return key in (ord("q"), 27)

    def save(self) -> None:
        if self.output_path is None:
            return

        frame = self._require_current_frame()
        if self._video_writer is None:
            self._video_writer = self._create_video_writer(frame)
        self._video_writer.write(frame)

    def _create_video_writer(self, frame: np.ndarray) -> cv2.VideoWriter:
        assert self.output_path is not None
        self.output_path.parent.mkdir(parents=True, exist_ok=True)

        height, width = frame.shape[:2]
        writer = cv2.VideoWriter(
            str(self.output_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            self.fps,
            (width, height),
        )
        if not writer.isOpened():
            writer.release()
            raise RuntimeError(f"Unable to create video: {self.output_path}")
        return writer

    def _require_current_frame(self) -> np.ndarray:
        if self.current_frame is None:
            raise RuntimeError("draw() must be called before show() or save()")
        return self.current_frame

    def close(self) -> None:
        if self._video_writer is not None:
            self._video_writer.release()
            self._video_writer = None
        if self._window_open:
            try:
                cv2.destroyWindow(self.window_name)
            except cv2.error:
                pass
            self._window_open = False
