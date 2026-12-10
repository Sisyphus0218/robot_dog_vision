"""CPU-only contract tests. No models, camera, SDK or network required.

Run: PYTHONPATH=src python -m unittest discover -s tests -p test_action_integration.py
"""

from dataclasses import asdict
from types import SimpleNamespace
import time
import unittest

from robot_dog_vision.pose.action_adapter import ActionAdapter
from robot_dog_vision.pose.nk_actions.recognition_utils import POINT_ARM_ANGLE_THRESHOLD
from robot_dog_vision.robot.robot_control import RobotVelocityController
from robot_dog_vision.robot.runner import parse_args


def crossed_pose():
    coordinates = {
        "left_shoulder": (200, 200), "right_shoulder": (400, 200),
        "left_hip": (220, 400), "right_hip": (380, 400),
        "left_wrist": (400, 210), "right_wrist": (200, 210),
        "left_elbow": (210, 300), "right_elbow": (390, 300),
    }
    return {name: SimpleNamespace(position_2d=SimpleNamespace(u=x, v=y), confidence=.95)
            for name, (x, y) in coordinates.items()}


class ActionTests(unittest.TestCase):
    def setUp(self):
        self.adapter = ActionAdapter()
        self.bbox = SimpleNamespace(x1=150, y1=100, x2=450, y2=450)

    def update(self, milliseconds, pose=True, track_id=1):
        frame = SimpleNamespace(timestamp_ms=milliseconds, frame_index=int(milliseconds / 50))
        return self.adapter.update(frame, crossed_pose() if pose else None, self.bbox, track_id)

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

    def test_sdk_dictionary_clipping_and_missing_pose(self):
        command = self.confirm()
        from robot_dog_vision.follow_controller import VelocityCommand
        command = VelocityCommand(vx=.2, vy=0., wz=0., valid=True)
        controller = RobotVelocityController(dry_run=True, limits=(.05, .05, .1))
        try:
            controller.update(asdict(command), frame_time=time.monotonic(), has_pose=True)
            controller._send_once()
            self.assertEqual(controller.snapshot()["velocity"], [.05, 0., 0.])
            controller.update(asdict(command), frame_time=time.monotonic(), has_pose=False)
            controller._send_once()
            self.assertEqual(controller.snapshot()["velocity"], [0., 0., 0.])
            controller.update(asdict(command), frame_time=time.monotonic()-1, has_pose=True)
            controller._send_once()
            self.assertEqual(controller.snapshot()["velocity"], [0., 0., 0.])
        finally:
            controller.close()

    def test_cli_blocks_live_db3(self):
        with self.assertRaises(SystemExit):
            parse_args(["--source", "db3", "--input", "recording.db3", "--robot", "live"])
        args = parse_args(["--source", "camera"])
        self.assertEqual(args.robot, "off")
        self.assertIsNone(args.image_dir)


if __name__ == "__main__":
    unittest.main()
