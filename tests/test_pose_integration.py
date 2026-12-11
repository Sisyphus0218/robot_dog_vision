"""Offline pose integration checks; CPU only, no checkpoints, media or SDK required.

Run: PYTHONPATH=src python -B -m unittest discover -s tests -p test_pose_integration.py
"""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from robot_dog_vision.follow_controller import VelocityCommand
from robot_dog_vision.pose.action_adapter import ActionAdapter
from robot_dog_vision.pose.nk_actions.recognition_utils import POINT_ARM_ANGLE_THRESHOLD
from robot_dog_vision.robot_dog_vision import ControlMode, RobotDogVision
from robot_dog_vision.source import RGBDFrame


def crossed_pose():
    coordinates = {
        "left_shoulder": (200, 200),
        "right_shoulder": (400, 200),
        "left_hip": (220, 400),
        "right_hip": (380, 400),
        "left_wrist": (400, 210),
        "right_wrist": (200, 210),
        "left_elbow": (210, 300),
        "right_elbow": (390, 300),
    }
    return {
        name: SimpleNamespace(position_2d=SimpleNamespace(u=x, v=y), confidence=0.95)
        for name, (x, y) in coordinates.items()
    }


class ActionTests(unittest.TestCase):

    def setUp(self):
        self.adapter = ActionAdapter()
        self.bbox = SimpleNamespace(x1=150, y1=100, x2=450, y2=450)

    def update(self, milliseconds, pose=True, track_id=1):
        frame = SimpleNamespace(
            timestamp_ms=milliseconds, frame_index=int(milliseconds / 50)
        )
        return self.adapter.update(
            frame, crossed_pose() if pose else None, self.bbox, track_id
        )

    def confirm(self):
        for ms in range(0, 501, 50):
            command = self.update(ms)
        return command

    def test_target_bbox_and_tested_threshold(self):
        self.update(1000)
        self.assertEqual(self.adapter.last_input["bbox"], [150, 100, 450, 450])
        self.assertEqual(self.adapter.last_input["timestamp"], 1.0)
        self.assertEqual(POINT_ARM_ANGLE_THRESHOLD, 135)

    def test_hold_mapping_gap_and_target_change(self):
        self.assertFalse(self.update(0).valid)
        command = self.confirm()
        self.assertTrue(command.valid)
        self.assertEqual(command.vx, 0.0)
        self.assertEqual(self.adapter.last_result["stable_label"], "arms_cross")
        self.assertTrue(self.update(550, pose=False).valid)
        self.assertFalse(self.update(650, pose=False).valid)
        self.adapter = ActionAdapter()
        self.confirm()
        self.assertFalse(self.update(550, track_id=2).valid)


class WaveTests(unittest.TestCase):
    def run_path(self, xs, ys=None, visibility=None, gap_at=None):
        from robot_dog_vision.pose.nk_actions.pose_recognizer import PoseRecognizer

        recognizer = PoseRecognizer(enable_static_hold=False)
        hits = []
        for i, x in enumerate(xs):
            y = ys[i] if ys else -0.3
            confidence = visibility[i] if visibility else 0.95
            points = {
                "left_shoulder": dict(x=200.0, y=200.0, visibility=0.95),
                "left_wrist": dict(
                    x=200 + 200 * x, y=200 + 200 * y, visibility=confidence
                ),
            }
            timestamp = i * 0.05 + (1 if gap_at is not None and i >= gap_at else 0)
            result = recognizer._detect_wave(
                dict(points=points, scale=200.0, timestamp=timestamp)
            )
            if result:
                hits.append(i)
        return hits

    def test_out_and_back_both_directions_and_one_shot(self):
        path = [0] * 5 + [0.1, 0.2, 0.3, 0.4, 0.5, 0.4, 0.3, 0.2, 0.1, 0]
        self.assertEqual(len(self.run_path(path + path)), 1)
        self.assertEqual(len(self.run_path([-x for x in path])), 1)

    def test_jitter_and_one_way_are_not_waves(self):
        self.assertEqual(self.run_path([0, 0.05, -0.05] * 20), [])
        self.assertEqual(self.run_path([0] * 5 + [0.1, 0.2, 0.3, 0.4, 0.5] * 1), [])

    def test_below_shoulder_low_confidence_loss_gap_and_jump(self):
        path = [0] * 5 + [0.1, 0.2, 0.3, 0.4, 0.5, 0.4, 0.3, 0.2, 0.1, 0]
        self.assertEqual(self.run_path(path, ys=[0.1] * len(path)), [])
        self.assertEqual(self.run_path(path, visibility=[0.5] * len(path)), [])
        visibility = [0.95] * len(path)
        visibility[10] = 0
        self.assertEqual(self.run_path(path, visibility=visibility), [])
        self.assertEqual(self.run_path(path, gap_at=10), [])
        self.assertEqual(self.run_path([0] * 5 + [0.8, 0, 0.8, 0] * 5), [])


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.vision = RobotDogVision.__new__(RobotDogVision)
        self.vision.mode = ControlMode.POSE_RECOGNITION
        self.vision.action_adapter = ActionAdapter()
        self.target = SimpleNamespace(
            id=1,
            pose=crossed_pose(),
            bbox=SimpleNamespace(x1=150, y1=100, x2=450, y2=450),
        )
        self.vision.person_tracker = SimpleNamespace(track=lambda frame: [self.target])
        self.vision.target_tracker = SimpleNamespace(
            track=lambda persons, index: self.target
        )

    def frame(self, milliseconds):
        return RGBDFrame(
            np.zeros((480, 640, 3), dtype=np.uint8),
            None,
            int(milliseconds / 50),
            milliseconds,
        )

    def test_target_input_and_static_confirmation(self):
        for ms in range(0, 501, 50):
            command = self.vision.process_frame(self.frame(ms))
        self.assertIs(self.vision.target, self.target)
        self.assertIsInstance(command, VelocityCommand)
        self.assertTrue(command.valid)
        self.assertEqual(command.vyaw, 0.0)
        self.assertEqual(
            self.vision.action_adapter.last_result["stable_label"], "arms_cross"
        )
        self.assertIs(self.vision.mode, ControlMode.POSE_RECOGNITION)
        self.target = None
        self.vision.process_frame(self.frame(550))
        command = self.vision.process_frame(self.frame(700))
        self.assertFalse(command.valid)
        self.assertIsNone(self.vision.target)

    def test_follow_position_is_estimated_once_and_cleared(self):
        from robot_dog_vision.utils import Point3D

        self.vision.mode = ControlMode.HUMAN_FOLLOW
        position = Point3D(200.0, 100.0, 2500.0)
        expected = VelocityCommand(0.1, 0.0, 0.0, True)
        with (
            patch.object(self.vision, "position_estimator", create=True) as estimator,
            patch.object(self.vision, "follow_controller", create=True) as controller,
        ):
            estimator.estimate.return_value = position
            controller.update.return_value = expected
            frame = self.frame(0)
            self.assertIs(self.vision.process_frame(frame), expected)
            estimator.estimate.assert_called_once_with(frame.depth_mm, self.target.pose)
            controller.update.assert_called_once_with(position, frame.timestamp_ms)
            self.assertIs(self.vision.target_position, position)
            self.target = None
            estimator.estimate.return_value = None
            self.vision.process_frame(self.frame(50))
            self.assertIsNone(self.vision.target)
            self.assertIsNone(self.vision.target_position)

    def test_pose_frame_clears_previous_follow_position(self):
        self.vision.target_position = object()
        self.vision.process_frame(self.frame(0))
        self.assertIsNone(self.vision.target_position)

    def test_wave_does_not_switch_mode(self):
        self.vision.action_adapter._track_id = self.target.id
        with patch.object(
            self.vision.action_adapter.recognizer,
            "recognize",
            return_value={"stable_label": "wave", "confidence": 0.95},
        ):
            command = self.vision.process_frame(self.frame(0))
        self.assertTrue(command.valid)
        self.assertEqual((command.vx, command.vy, command.vyaw), (0.0, 0.0, 0.0))
        self.assertIs(self.vision.mode, ControlMode.POSE_RECOGNITION)

    def test_follow_branch_does_not_call_action_adapter(self):
        self.vision.mode = ControlMode.HUMAN_FOLLOW
        expected = VelocityCommand(0.1, 0.0, 0.1, True)
        with (
            patch.object(self.vision, "follow_human", return_value=expected) as follow,
            patch.object(
                self.vision.action_adapter,
                "update",
                side_effect=AssertionError("pose called"),
            ),
        ):
            frame = self.frame(0)
            command = self.vision.process_frame(frame)
        follow.assert_called_once_with(rgbd_frame=frame, target=self.target)
        self.assertIs(command, expected)


if __name__ == "__main__":
    unittest.main()
