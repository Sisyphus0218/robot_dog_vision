"""将视觉速度接入 Yobotics SDK；独立定时发送并丢弃过期命令。"""

import math
import os
import threading
import time


ZERO = (0.0, 0.0, 0.0)


class StandDownRequested(Exception):
    """用户在启动期间请求蹲下退出；不是 SDK 故障。"""


class RobotVelocityController:
    """每 50 ms 发送速度。只有 live 模式会创建 SDK/LCM 对象。

    帧新鲜度使用本机 monotonic 时间，不能传入相机时间或 DB3 时间戳。
    sport/subscriber 参数供离线测试注入；正常运行由本类创建 SDK 客户端。
    """

    def __init__(
        self, *, dry_run=False, lcm_url=None, require_state=True,
        period=0.05, command_timeout=0.5, state_timeout=2.0,
        state_wait=5.0, stand_seconds=10.0, stand_only=False, stand_down_seconds=10.0,
        limits=(0.20, 0.15, 0.30), signs=(1, 1, 1),
        sport=None, subscriber=None,
    ):
        for name, value in (
            ("period", period), ("command_timeout", command_timeout),
            ("state_timeout", state_timeout), ("state_wait", state_wait),
            ("stand_down_seconds", stand_down_seconds),
        ):
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if period > command_timeout:
            raise ValueError("control period must not exceed command timeout")
        if not math.isfinite(stand_seconds) or stand_seconds < 0:
            raise ValueError("stand_seconds must be finite and nonnegative")
        if len(limits) != 3 or any(not math.isfinite(x) or x <= 0 for x in limits):
            raise ValueError("limits must contain three finite positive values")
        if len(signs) != 3 or any(x not in (-1, 1) for x in signs):
            raise ValueError("signs must contain three values of -1 or 1")
        self.dry_run = dry_run
        self.require_state = require_state
        self.lcm_url = lcm_url
        # Resolve channels from the loaded SDK only in live mode.
        self.command_channel = "SDK-defined"
        self.state_channel = "SDK-defined"
        self.period = period
        self.command_timeout = command_timeout
        self.state_timeout = state_timeout
        self.state_wait = state_wait
        self.stand_seconds = stand_seconds
        self.stand_only = stand_only
        self.stand_down_seconds = stand_down_seconds
        self.limits = tuple(limits)
        self.signs = tuple(signs)
        self._sport = sport
        self._subscriber = subscriber
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._state_received = threading.Event()
        self._stand_down_requested = threading.Event()
        self._stand_down_started = None
        self._thread = None
        self._started = False
        self._closed = False
        self._engaged = False
        self._velocity = ZERO
        self._frame_time = None
        self._command_reason = "waiting_for_frame"
        self._state_time = None
        self._fault = 0
        self._error = None
        self._sent_velocity = ZERO
        self._sent_reason = "not_started"
        self._sent_count = 0

    def _on_state(self, message):
        if not self.require_state:
            return
        with self._lock:
            self._state_time = time.monotonic()
            self._fault = int(message.fault)
            # Latch a reported fault even if a subsequent packet clears it.
            if self._fault and self._engaged:
                self._error = RuntimeError(f"robot reported fault={self._fault}")
            self._state_received.set()

    def _state_problem(self, now):
        if self.dry_run or not self.require_state:
            return None
        if self._fault:
            return f"robot reported fault={self._fault}"
        if self._state_time is None or now - self._state_time > self.state_timeout:
            return f"robot state timed out on {self.state_channel}"
        return None

    def start(self):
        if self._closed:
            raise RuntimeError("controller is closed")
        if self._started:
            return self
        try:
            if not self.dry_run:
                import yobotics_sdk_py
                from yobotics_sdk_py import SportClient
                from yobotics_sdk_py.sport_client import ROBOT_SDK_SPORT

                self.command_channel = ROBOT_SDK_SPORT
                self.lcm_url = self.lcm_url or os.environ.get("YOBOTICS_LCM_URL") or \
                    "udpm://239.255.76.67:7667?ttl=255"
                print(f"Python SDK: {yobotics_sdk_py.__file__}", flush=True)
                print(f"LCM URL: {self.lcm_url}; command channel: {self.command_channel}", flush=True)

                if self._sport is None:
                    self._sport = SportClient(self.lcm_url)
                if self.require_state:
                    from yobotics_sdk_py import ChannelSubscriber
                    from yobotics_sdk_py.state_client import ROBOT_SDK_STATE

                    self.state_channel = ROBOT_SDK_STATE
                    if self._subscriber is None:
                        self._subscriber = ChannelSubscriber(self.lcm_url)
                    self._subscriber.setCallback("sport_client_state", self._on_state)
                    print(f"Waiting for robot state: {self.state_channel}", flush=True)
                    if not self._state_received.wait(self.state_wait):
                        raise RuntimeError(
                            f"No robot state received on {self.state_channel} within "
                            f"{self.state_wait:g}s; check robot controller, LCM URL, "
                            "multicast route, channels and message schema. "
                            "Run python -B nk_1009/diagnose_lcm.py --seconds 10 "
                            "to inspect incoming packets without sending commands. "
                            "No mode command was sent."
                        )
                else:
                    self.state_channel = None
                    print(
                        "Robot state feedback: DISABLED; publishing commands without "
                        "state subscription, fault feedback or state timeout checks.",
                        flush=True,
                    )
                self._check_startup_state()
                self._engaged = True
                stand_started = time.monotonic()
                print(f"Robot startup: requesting RecoveryStand; holding for {self.stand_seconds:g}s", flush=True)
                self._sport.RecoveryStand()
                # Move(0, 0, 0) repeats the current SDK mode during stand-up.
                deadline = time.monotonic() + self.stand_seconds
                while time.monotonic() < deadline:
                    self._check_startup_state()
                    self._sport.Move(*ZERO)
                    time.sleep(min(self.period, max(0.0, deadline - time.monotonic())))
                self._check_startup_state()
                if self.stand_only:
                    print("Robot startup: holding RecoveryStand; all velocity outputs remain zero", flush=True)
                else:
                    print(
                        f"Robot startup: requesting RLWalk after {time.monotonic() - stand_started:.2f}s "
                        "(timed transition; standing posture has not been confirmed)",
                        flush=True,
                    )
                    self._sport.RLWalk()
                self._sport.Move(*ZERO)
            self._started = True
            self._thread = threading.Thread(
                target=self._send_loop, name="pose-sdk-control", daemon=True,
            )
            self._thread.start()
            print(
                f"Robot output: {'DRY RUN' if self.dry_run else 'LIVE'} "
                f"channel={self.command_channel} hz={1 / self.period:g} "
                f"state_feedback={'required' if self.require_state else 'disabled'} "
                f"stand_only={self.stand_only} "
                f"timeout={self.command_timeout:g}s limits={self.limits} signs={self.signs}",
                flush=True,
            )
            return self
        except BaseException:
            self.close()
            raise

    def _check_startup_state(self):
        if self.stand_down_requested:
            raise StandDownRequested()
        with self._lock:
            if self._error is not None:
                raise RuntimeError("Robot startup aborted") from self._error
            problem = self._state_problem(time.monotonic())
        if problem:
            raise RuntimeError(problem)

    @property
    def stand_down_requested(self):
        return self._stand_down_requested.is_set()

    def request_stand_down(self):
        """按键线程只提交退出请求；SDK 调用仍由控制线程/关闭流程串行执行。"""
        with self._lock:
            if self._closed:
                return
            self._stand_down_requested.set()
            self._velocity = ZERO
            self._frame_time = None

    def _begin_stand_down(self):
        # Caller serializes this with other SDK calls. Never repeat the mode switch.
        if self._stand_down_started is not None:
            return
        if not self.dry_run:
            self._sport.Move(*ZERO)
            self._sport.StandDown()
        self._stand_down_started = time.monotonic()
        self._sent_velocity = ZERO
        self._sent_reason = "stand_down"
        print(
            f"Robot shutdown: {'DRY RUN ' if self.dry_run else ''}requesting StandDown; "
            f"holding zero velocity for {self.stand_down_seconds:g}s before exit",
            flush=True,
        )

    def _finish_stand_down(self):
        # The background sender has already been joined by close().
        with self._lock:
            if self._error is not None:
                raise RuntimeError(f"cannot request StandDown after control error: {self._error}")
            problem = self._state_problem(time.monotonic())
            if problem:
                raise RuntimeError(problem)
            self._begin_stand_down()
        deadline = self._stand_down_started + self.stand_down_seconds
        while time.monotonic() < deadline:
            self._send_once()
            self.check_health()
            time.sleep(min(self.period, max(0.0, deadline - time.monotonic())))
        print("Robot shutdown: StandDown wait finished; posture has not been confirmed", flush=True)

    def update(self, command, *, frame_time, has_pose=True):
        """提交本帧结果；无人体、无效值、超时帧都变为零速度。"""
        self.check_health()
        now = time.monotonic()
        velocity = ZERO
        reason = "invalid_command"
        if not has_pose:
            reason = "no_pose"
        elif command.get("valid", False):
            try:
                values = (
                    float(command["vx"]), float(command["vy"]),
                    float(command["wz"] if "wz" in command else command["vyaw"]),
                )
                if not all(math.isfinite(x) for x in values):
                    raise ValueError("nonfinite velocity")
                velocity = tuple(
                    max(-limit, min(limit, value * sign))
                    for value, limit, sign in zip(values, self.limits, self.signs)
                )
                reason = "command"
            except (KeyError, TypeError, ValueError, OverflowError):
                reason = "malformed_command"
        if not math.isfinite(frame_time) or frame_time > now or now - frame_time > self.command_timeout:
            velocity, reason = ZERO, "stale_frame"
            frame_time = None
        with self._lock:
            if self._closed:
                raise RuntimeError("controller is closed")
            if self.stand_down_requested:
                velocity, reason, frame_time = ZERO, "stand_down", None
            self._velocity = velocity
            self._frame_time = frame_time
            self._command_reason = reason

    def _send_once(self):
        with self._lock:
            now = time.monotonic()
            problem = self._state_problem(now)
            if problem and self._error is None:
                self._error = RuntimeError(problem)
            velocity, reason = self._velocity, self._command_reason
            if self._error is not None:
                velocity, reason = ZERO, "robot_error"
            elif self.stand_down_requested:
                self._begin_stand_down()
                velocity, reason = ZERO, "stand_down"
            elif self.stand_only:
                velocity, reason = ZERO, "stand_only"
            elif self._frame_time is not None and now - self._frame_time > self.command_timeout:
                velocity, reason = ZERO, "command_timeout"
            if not self.dry_run:
                self._sport.Move(*velocity)
            self._sent_velocity = velocity
            self._sent_reason = reason
            self._sent_count += 1

    def _send_loop(self):
        while not self._stop.is_set():
            try:
                self._send_once()
            except Exception as error:
                with self._lock:
                    self._error = error
                    self._velocity = ZERO
                    self._frame_time = None
                # Retry zero on the next tick if the transport recovers.
            self._stop.wait(self.period)

    def check_health(self):
        with self._lock:
            error = self._error
        if error is not None:
            raise RuntimeError(f"Robot control stopped: {error}") from error

    def snapshot(self):
        """记录实际最近一次发送值；不代表狗端已执行或实际测量速度。"""
        with self._lock:
            return {
                "mode": "dry-run" if self.dry_run else "live",
                "state_feedback": "required" if self.require_state else "disabled",
                "stand_only": self.stand_only,
                "stand_down_requested": self.stand_down_requested,
                "velocity": list(self._sent_velocity),
                "reason": self._sent_reason,
                "sent_count": self._sent_count,
                "error": None if self._error is None else str(self._error),
            }

    def close(self):
        """按键退出时完成蹲下保活；其他退出保持原有清零和关闭流程。"""
        if self._closed:
            return
        self._closed = True
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
        try:
            if self.stand_down_requested and (self._engaged or (self.dry_run and self._started)):
                try:
                    self._finish_stand_down()
                except Exception as error:
                    self._error = error
                    print(f"StandDown shutdown aborted: {error}", flush=True)
            if self._sport is not None and self._engaged:
                for _ in range(3):
                    try:
                        self._sport.Move(*ZERO)
                    except Exception as error:
                        print(f"Failed to send stop command: {error}", flush=True)
                    time.sleep(self.period)
        finally:
            try:
                if self._sport is not None:
                    try:
                        self._sport.SetSdkCommunicationEnabled(False)
                    finally:
                        self._sport.close()
            finally:
                if self._subscriber is not None:
                    self._subscriber.close()

    def __enter__(self):
        return self.start()

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
