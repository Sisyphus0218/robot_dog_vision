"""离线验证机器人输出；不创建真实 LCM socket。"""

import contextlib
import io
from pathlib import Path
import sys
import tempfile
import threading
import time
import types
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "python_sdk"))

from robot_dog_vision.robot.robot_control import RobotVelocityController, StandDownRequested
from robot_dog_vision.robot import runner


def command(vx=0.2, vy=0.0, vyaw=0.0, valid=True):
    return {"vx": vx, "vy": vy, "vyaw": vyaw, "valid": valid}


class FakeSport:
    def __init__(self):
        self.calls = []
        self.condition = threading.Condition()

    def record(self, name, *values):
        with self.condition:
            self.calls.append((name, values))
            self.condition.notify_all()

    def RecoveryStand(self):
        self.record("stand")

    def RLWalk(self):
        self.record("walk")

    def StandDown(self):
        self.record("down")

    def Move(self, *values):
        self.record("move", *values)

    def SetSdkCommunicationEnabled(self, enabled):
        self.record("enabled", enabled)

    def close(self):
        self.record("close")

    def wait_move(self, velocity, since=0):
        with self.condition:
            return self.condition.wait_for(
                lambda: ("move", tuple(velocity)) in self.calls[since:], timeout=1.0,
            )


class FakeSubscriber:
    def __init__(self, emit_on_start=True, fault=0):
        self.emit_on_start = emit_on_start
        self.fault = fault
        self.callback = None
        self.closed = False

    def setCallback(self, name, callback):
        self.callback = callback
        if self.emit_on_start:
            self.emit(self.fault)

    def emit(self, fault=0):
        self.callback(types.SimpleNamespace(fault=fault))

    def close(self):
        self.closed = True


class RobotControlTest(unittest.TestCase):
    def setUp(self):
        self.output = contextlib.redirect_stdout(io.StringIO())
        self.output.__enter__()
        self.addCleanup(self.output.__exit__, None, None, None)

    def create(self, **kwargs):
        sport = FakeSport()
        subscriber = kwargs.pop("subscriber", FakeSubscriber())
        settings = dict(period=0.005, command_timeout=0.08, state_timeout=2.0,
                        state_wait=0.02, stand_seconds=0)
        settings.update(kwargs)
        controller = RobotVelocityController(sport=sport, subscriber=subscriber, **settings)
        self.addCleanup(controller.close)
        return controller, sport, subscriber

    def test_stand_walk_and_shutdown_zero_order(self):
        controller, sport, subscriber = self.create()
        controller.start()
        controller.update(command(), frame_time=time.monotonic())
        self.assertTrue(sport.wait_move((0.2, 0, 0)))
        controller.close()
        self.assertEqual(sport.calls[0:2], [("stand", ()), ("walk", ())])
        self.assertEqual(sport.calls[-5:-2], [("move", (0.0, 0.0, 0.0))] * 3)
        self.assertEqual(sport.calls[-2:], [("enabled", (False,)), ("close", ())])
        self.assertTrue(subscriber.closed)
        count = len(sport.calls)
        controller.close()
        self.assertEqual(len(sport.calls), count)

    def test_default_stand_holds_ten_seconds_before_walk(self):
        clock = types.SimpleNamespace(now=0.0)
        clock.monotonic = lambda: clock.now
        clock.sleep = lambda seconds: setattr(clock, "now", clock.now + seconds)
        sport = FakeSport()
        walk_times = []
        original_walk = sport.RLWalk
        sport.RLWalk = lambda: (walk_times.append(clock.now), original_walk())
        with patch("robot_dog_vision.robot.robot_control.time", clock), \
             patch("robot_dog_vision.robot.robot_control.threading.Thread"):
            with RobotVelocityController(sport=sport, require_state=False):
                self.assertEqual(len(walk_times), 1)
                self.assertGreaterEqual(walk_times[0], 10.0)
                self.assertLess(walk_times[0], 10.1)
                self.assertGreaterEqual(sum(name == "move" for name, _ in sport.calls), 190)

    def test_key_stops_motion_then_holds_down_before_closing(self):
        for stand_only in (False, True):
            with self.subTest(stand_only=stand_only):
                controller, sport, _ = self.create(stand_only=stand_only, stand_down_seconds=0.04)
                down_time = []
                sport.StandDown = lambda: (down_time.append(time.monotonic()), sport.record("down"))
                controller.start()
                controller.update(command(), frame_time=time.monotonic())
                if not stand_only:
                    self.assertTrue(sport.wait_move((0.2, 0, 0)))
                controller.request_stand_down()
                # A main thread blocked in vision need not process a frame for the key to take effect.
                with sport.condition:
                    self.assertTrue(sport.condition.wait_for(lambda: bool(down_time), timeout=1))
                controller.update(command(vx=1), frame_time=time.monotonic())
                controller.request_stand_down()  # repeated keys cannot restart the timer or mode
                controller.close()
                self.assertGreaterEqual(time.monotonic() - down_time[0], 0.04)
                self.assertEqual(len(down_time), 1)
                index = sport.calls.index(("down", ()))
                self.assertEqual(sport.calls[index - 1], ("move", (0.0, 0.0, 0.0)))
                moves = [values for name, values in sport.calls[index + 1:] if name == "move"]
                self.assertGreaterEqual(len(moves), 4)
                self.assertTrue(all(values == (0, 0, 0) for values in moves))
                self.assertEqual(sport.calls[-2:], [("enabled", (False,)), ("close", ())])

    def test_key_during_startup_crouches_without_entering_walk(self):
        controller, sport, _ = self.create(stand_seconds=10, stand_down_seconds=0.01)
        original_stand = sport.RecoveryStand
        sport.RecoveryStand = lambda: (original_stand(), controller.request_stand_down())
        with self.assertRaises(StandDownRequested):
            controller.start()
        self.assertIn(("down", ()), sport.calls)
        self.assertNotIn(("walk", ()), sport.calls)
        self.assertEqual(sport.calls[-1], ("close", ()))

    def test_exit_request_before_engagement_sends_no_motion(self):
        controller, sport, _ = self.create()
        controller.request_stand_down()
        with self.assertRaises(StandDownRequested):
            controller.start()
        self.assertFalse(any(name in ("stand", "walk", "down", "move") for name, _ in sport.calls))

    def test_fault_prevents_new_down_mode_but_still_clears_velocity(self):
        controller, sport, subscriber = self.create(stand_down_seconds=0.01)
        controller.start()
        subscriber.emit(17)
        controller.request_stand_down()
        controller.close()
        self.assertNotIn(("down", ()), sport.calls)
        self.assertEqual(sport.calls[-5:-2], [("move", (0.0, 0.0, 0.0))] * 3)

    def test_failed_down_request_closes_transport_and_clears_velocity(self):
        controller, sport, _ = self.create(stand_down_seconds=0.01)
        controller.start()
        with patch.object(sport, "StandDown", side_effect=OSError("down publish failed")):
            controller.request_stand_down()
            controller.close()
        self.assertIn("down publish failed", controller.snapshot()["error"])
        self.assertEqual(sport.calls[-2:], [("enabled", (False,)), ("close", ())])

    def test_dry_run_down_exit_never_creates_sdk(self):
        with patch("yobotics_sdk_py.SportClient", side_effect=AssertionError("network")), \
             patch("yobotics_sdk_py.ChannelSubscriber", side_effect=AssertionError("network")):
            with RobotVelocityController(dry_run=True, period=0.005, stand_down_seconds=0.01) as controller:
                controller.request_stand_down()
            self.assertEqual(controller.snapshot()["reason"], "stand_down")

    def test_no_state_never_sends_mode_or_velocity(self):
        controller, sport, subscriber = self.create(subscriber=FakeSubscriber(False))
        with self.assertRaisesRegex(RuntimeError, "No robot state"):
            controller.start()
        self.assertFalse(any(name in ("stand", "walk", "move") for name, _ in sport.calls))
        self.assertTrue(subscriber.closed)

    def test_fault_at_start_prevents_control(self):
        controller, sport, _ = self.create(subscriber=FakeSubscriber(fault=17))
        with self.assertRaisesRegex(RuntimeError, "fault=17"):
            controller.start()
        self.assertFalse(any(name in ("stand", "walk", "move") for name, _ in sport.calls))

    def test_stand_only_still_requires_state_unless_explicitly_disabled(self):
        controller, sport, subscriber = self.create(stand_only=True, subscriber=FakeSubscriber(False))
        with self.assertRaisesRegex(RuntimeError, "No robot state"):
            controller.start()
        self.assertFalse(any(name in ("stand", "walk", "move") for name, _ in sport.calls))
        self.assertTrue(subscriber.closed)

    def test_camera_stall_zeroes_without_another_update(self):
        controller, sport, _ = self.create()
        controller.start()
        controller.update(command(), frame_time=time.monotonic())
        self.assertTrue(sport.wait_move((0.2, 0, 0)))
        count = len(sport.calls)
        self.assertTrue(sport.wait_move((0, 0, 0), since=count))
        self.assertEqual(controller.snapshot()["reason"], "command_timeout")

    def test_stale_inference_result_cannot_restart_motion(self):
        controller, sport, _ = self.create()
        controller.start()
        count = len(sport.calls)
        controller.update(command(), frame_time=time.monotonic() - 1)
        self.assertTrue(sport.wait_move((0, 0, 0), since=count))
        self.assertNotIn(("move", (0.2, 0.0, 0.0)), sport.calls)
        self.assertEqual(controller.snapshot()["reason"], "stale_frame")

    def test_limits_signs_and_vyaw_alias(self):
        controller, sport, _ = self.create(signs=(1, -1, -1))
        controller.start()
        controller.update({"vx": 10, "vy": 10, "vyaw": -10, "valid": True},
                          frame_time=time.monotonic())
        self.assertTrue(sport.wait_move((0.2, -0.15, 0.3)))

    def test_invalid_lost_pose_and_nonfinite_all_stop(self):
        controller, sport, _ = self.create()
        controller.start()
        for value, has_pose in (
            (command(valid=False), True), (command(), False),
            (command(vx=float("nan")), True), (command(vyaw=float("inf")), True),
            ({"valid": True}, True), (command(vy=None), True),
        ):
            controller.update(command(), frame_time=time.monotonic())
            self.assertTrue(sport.wait_move((0.2, 0, 0), since=len(sport.calls)))
            controller.update(value, frame_time=time.monotonic(), has_pose=has_pose)
            self.assertTrue(sport.wait_move((0, 0, 0), since=len(sport.calls)))

    def test_state_loss_latches_stop(self):
        controller, sport, subscriber = self.create(state_timeout=0.04, command_timeout=1.0)
        controller.start()
        controller.update(command(), frame_time=time.monotonic())
        self.assertTrue(sport.wait_move((0.2, 0, 0)))
        self.assertTrue(sport.wait_move((0, 0, 0), since=len(sport.calls)))
        subscriber.emit()
        with self.assertRaisesRegex(RuntimeError, "state timed out"):
            controller.update(command(), frame_time=time.monotonic())

    def test_fault_latches_even_after_recovery(self):
        controller, sport, subscriber = self.create()
        controller.start()
        controller.update(command(), frame_time=time.monotonic())
        self.assertTrue(sport.wait_move((0.2, 0, 0)))
        subscriber.emit(9)
        subscriber.emit(0)
        self.assertTrue(sport.wait_move((0, 0, 0), since=len(sport.calls)))
        with self.assertRaisesRegex(RuntimeError, "fault=9"):
            controller.check_health()

    def test_publish_failure_stops_and_reaches_main_thread(self):
        for require_state in (True, False):
            with self.subTest(require_state=require_state):
                controller, sport, _ = self.create(require_state=require_state)
                controller.start()
                original_move = sport.Move

                def fail_moving(*values):
                    if any(values):
                        raise OSError("transport failure")
                    original_move(*values)

                sport.Move = fail_moving
                controller.update(command(), frame_time=time.monotonic())
                deadline = time.monotonic() + 1
                while controller.snapshot()["error"] is None and time.monotonic() < deadline:
                    threading.Event().wait(0.005)
                with self.assertRaisesRegex(RuntimeError, "transport failure"):
                    controller.check_health()
                self.assertTrue(sport.wait_move((0, 0, 0), since=len(sport.calls)))
                controller.close()

    def test_dry_run_never_creates_sdk_clients(self):
        with patch("yobotics_sdk_py.SportClient", side_effect=AssertionError("network")), \
             patch("yobotics_sdk_py.ChannelSubscriber", side_effect=AssertionError("network")):
            with RobotVelocityController(dry_run=True, period=0.005) as controller:
                controller.update(command(), frame_time=time.monotonic())
                deadline = time.monotonic() + 1
                while controller.snapshot()["velocity"] != [0.2, 0.0, 0.0] and time.monotonic() < deadline:
                    threading.Event().wait(0.005)
                self.assertEqual(controller.snapshot()["velocity"], [0.2, 0.0, 0.0])

    def test_bad_configuration_is_rejected(self):
        for settings in ({"period": 0}, {"limits": (1, 2, float("nan"))},
                         {"signs": (0, 1, 1)}, {"command_timeout": float("inf")},
                         {"stand_down_seconds": 0}, {"stand_down_seconds": float("nan")}):
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                RobotVelocityController(**settings)


class RunnerTest(unittest.TestCase):
    def test_failed_camera_start_cleanup_preserves_original_error(self):
        class Pipeline:
            def start(self, config):
                raise RuntimeError("camera unavailable")

            def stop(self):
                raise AssertionError("must not stop a pipeline that never started")

        config = types.SimpleNamespace(enable_stream=lambda *args: None)
        rs = types.SimpleNamespace(pipeline=Pipeline, config=lambda: config,
                                   stream=types.SimpleNamespace(color=1, depth=2),
                                   format=types.SimpleNamespace(bgr8=1, z16=2))
        with patch.dict(sys.modules, {"pyrealsense2": rs}):
            source = runner.RealSenseColorSource()
            try:
                with self.assertRaisesRegex(RuntimeError, "camera unavailable"):
                    source.open()
            finally:
                source.close()

    def test_db3_cannot_control_hardware(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            runner.parse_args(["--source", "db3", "--input", "a.db3", "--robot", "live"])

    def test_default_is_off_and_dry_run_does_not_resolve_sdk_channels(self):
        args = runner.parse_args(["--source", "camera"])
        self.assertEqual(args.robot, "off")
        args.robot = "dry-run"
        controller = runner._create_robot_controller(args)
        self.assertEqual(controller.command_channel, "SDK-defined")
        self.assertEqual(controller.state_channel, "SDK-defined")
        self.assertTrue(controller.require_state)
        self.assertEqual(controller.stand_seconds, 10.0)
        self.assertEqual(controller.stand_down_seconds, 10.0)

    def test_no_state_feedback_flag_selects_publish_only_controller(self):
        args = runner.parse_args(["--source", "camera", "--robot", "live", "--no-state-feedback"])
        controller = runner._create_robot_controller(args)
        self.assertFalse(controller.require_state)
        self.assertFalse(controller.dry_run)
        self.assertEqual(controller.snapshot()["state_feedback"], "disabled")

    def test_stand_only_flag_selects_zero_velocity_standing_controller(self):
        args = runner.parse_args(["--source", "camera", "--robot", "live",
                                  "--no-state-feedback", "--stand-only"])
        controller = runner._create_robot_controller(args)
        self.assertTrue(controller.stand_only)
        self.assertFalse(controller.require_state)
        self.assertFalse(controller.dry_run)

    def test_runner_stops_before_camera_cleanup_on_failure(self):
        events = []
        source = types.SimpleNamespace(
            open=lambda: events.append("source_open"),
            close=lambda: events.append("source_close"),
            read=lambda: types.SimpleNamespace(color_bgr=None, frame_index=0, timestamp_ms=0,
                                             depth_mm=None, intrinsics=None),
        )
        pipeline = types.SimpleNamespace(
            process_frame=lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("inference failed")),
            close=lambda: events.append("pipeline_close"),
        )

        class Controller:
            stand_down_requested = False

            def request_stand_down(self):
                self.stand_down_requested = True

            def __enter__(self):
                events.append("robot_start")
                return self

            def __exit__(self, *args):
                events.append("robot_stop")

            def check_health(self):
                pass

        # Exercise the real runner cleanup without requiring a camera/MediaPipe.
        modules = {
            "cv2": types.ModuleType("cv2"),
            "robot_dog_vision.robot.pipeline": types.SimpleNamespace(RobotPosePipeline=lambda **kw: pipeline),
            "robot_dog_vision.robot.visualization": types.SimpleNamespace(draw_pose_result=lambda *a: None),
        }
        with tempfile.TemporaryDirectory() as output, patch.dict(sys.modules, modules), \
             patch.object(runner, "_create_source", return_value=(source, "fake")), \
             patch.object(runner, "_create_robot_controller", return_value=Controller()):
            args = runner.parse_args(["--source", "camera", "--robot", "live",
                                      "--no-video", "--output-dir", output])
            with self.assertRaisesRegex(RuntimeError, "inference failed"):
                runner.run(args)
        self.assertEqual(events, ["source_open", "robot_start", "robot_stop", "source_close", "pipeline_close"])


if __name__ == "__main__":
    unittest.main()
