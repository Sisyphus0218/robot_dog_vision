"""DB3 离线视频和 D435IF 实时流的独立姿态测试入口。"""

import argparse
import json
import math
import signal
import time
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path

from robot_dog_vision.source.nk_color_source import (
    DEFAULT_COLOR_TOPIC,
    DEFAULT_FPS,
    DEFAULT_HEIGHT,
    DEFAULT_WIDTH,
    DB3ColorSource,
    RealSenseColorSource,
)
from .robot_control import RobotVelocityController, StandDownRequested
from .terminal_keys import TerminalExitKeys


DEFAULT_OUTPUT_ROOT = Path("results")
OUTPUT_VIDEO_NAME = "pose_result.mp4"
PREDICTIONS_NAME = "predictions.jsonl"
KEYPOINTS_NAME = "keypoints.jsonl"
DISPLAY_WINDOW_NAME = "Pose Test"


def _positive_float(value):
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("must be finite and positive")
    return number


def _nonnegative_float(value):
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise argparse.ArgumentTypeError("must be finite and nonnegative")
    return number


def parse_args(argv=None):
    """功能：解析 DB3 或 RealSense 测试参数。

    输入：命令行参数。
    输出：argparse.Namespace。
    """
    parser = argparse.ArgumentParser(description="YOLO/MediaPipe NK pose control")
    parser.add_argument("--device", default="cpu", help="视觉推理设备，例如 cpu 或 cuda")
    parser.add_argument("--image-dir", help="提供注册图片时启用 ReID；默认选择最高置信度目标")
    parser.add_argument("--source", choices=("db3", "camera"), required=True)
    parser.add_argument("--input", help="DB3 文件路径；source=db3 时必填")
    parser.add_argument("--topic", default=DEFAULT_COLOR_TOPIC, help="DB3 彩色图像 topic")
    parser.add_argument("--serial", help="RealSense 序列号；只有一台相机时可省略")
    parser.add_argument("--width", type=int, default=DEFAULT_WIDTH)
    parser.add_argument("--height", type=int, default=DEFAULT_HEIGHT)
    parser.add_argument("--fps", type=int, default=DEFAULT_FPS)
    parser.add_argument("--output-dir", help="结果目录；默认写入当前目录 results")
    parser.add_argument("--display", action="store_true", help="实时显示结果；机器人模式按 2/q/Esc 蹲下后退出")
    parser.add_argument("--no-video", action="store_true", help="不保存标注视频")
    parser.add_argument("--save-keypoints", action="store_true", help="保存逐帧关键点 JSONL")
    parser.add_argument("--max-frames", type=int, default=0, help="最多处理帧数，0 表示不限")
    parser.add_argument("--disable-static-hold", action="store_true", help="关闭静态动作持续确认")
    robot = parser.add_argument_group("机器狗 SDK 输出")
    robot.add_argument("--robot", choices=("off", "dry-run", "live"), default="off",
                       help="off=仅识别；dry-run=验证发送逻辑且不联网；live=控制实机")
    robot.add_argument("--lcm-url", help="默认使用 YOBOTICS_LCM_URL 或 SDK 默认地址")
    robot.add_argument("--no-state-feedback", action="store_true",
                       help="仅发布指令，不订阅/等待状态；关闭回传故障与状态超时检查")
    robot.add_argument("--control-hz", type=_positive_float, default=20.0)
    robot.add_argument("--command-timeout", type=_positive_float, default=0.5,
                       help="帧读取+推理结果有效期，秒；过期发送零速度")
    robot.add_argument("--state-timeout", type=_positive_float, default=2.0,
                       help="机器人状态超时，秒；--no-state-feedback 时不使用")
    robot.add_argument("--state-wait", type=_positive_float, default=5.0,
                       help="启动等待真实状态的最长时间，秒；--no-state-feedback 时不使用")
    robot.add_argument("--stand-seconds", type=_nonnegative_float, default=10.0)
    robot.add_argument("--stand-down-seconds", type=_positive_float, default=10.0,
                       help="按 2/q 蹲下后退出前的保活时间（秒），默认 10")
    robot.add_argument("--stand-only", action="store_true",
                       help="诊断起立：持续保持 RecoveryStand 和零速度，不切换行走模式")
    robot.add_argument("--max-vx", type=_positive_float, default=0.20)
    robot.add_argument("--max-vy", type=_positive_float, default=0.15)
    robot.add_argument("--max-vyaw", type=_positive_float, default=0.30)
    robot.add_argument("--vx-sign", type=int, choices=(-1, 1), default=1)
    robot.add_argument("--vy-sign", type=int, choices=(-1, 1), default=1)
    robot.add_argument("--vyaw-sign", type=int, choices=(-1, 1), default=1)
    args = parser.parse_args(argv)
    if args.robot == "live" and args.source != "camera":
        parser.error("--robot live requires --source camera; DB3 supports off/dry-run only")
    if args.source == "db3" and not args.input:
        parser.error("--input is required when --source=db3")
    if 1.0 / args.control_hz > args.command_timeout:
        parser.error("control period must not exceed --command-timeout")
    if args.max_frames < 0:
        parser.error("--max-frames must be nonnegative")
    return args


def _create_robot_controller(args):
    if args.robot == "off":
        return None
    if args.robot == "live" and args.source != "camera":
        raise ValueError("Live robot control requires a live camera")
    return RobotVelocityController(
        dry_run=args.robot == "dry-run", lcm_url=args.lcm_url,
        require_state=not args.no_state_feedback,
        period=1.0 / args.control_hz, command_timeout=args.command_timeout,
        state_timeout=args.state_timeout, state_wait=args.state_wait,
        stand_seconds=args.stand_seconds, stand_only=args.stand_only,
        stand_down_seconds=args.stand_down_seconds,
        limits=(args.max_vx, args.max_vy, args.max_vyaw),
        signs=(args.vx_sign, args.vy_sign, args.vyaw_sign),
    )


def run(args):
    """功能：运行独立姿态识别并保存视频及 JSONL 结果。

    输入：parse_args 返回的参数对象。
    输出：包含输出路径、处理帧数和平均耗时的汇总字典。
    """
    controller = _create_robot_controller(args)
    import cv2
    from .pipeline import RobotPosePipeline
    from .visualization import draw_pose_result

    source, source_name = _create_source(args)
    output_dir = _output_dir(args.output_dir, source_name)
    output_dir.mkdir(parents=True, exist_ok=True)
    predictions_path = output_dir / PREDICTIONS_NAME
    keypoints_path = output_dir / KEYPOINTS_NAME
    video_path = output_dir / OUTPUT_VIDEO_NAME

    writer = None
    processed = 0
    pose_frames = 0
    total_inference_ms = 0.0
    wall_start = time.perf_counter()

    try:
        with ExitStack() as stack:
            pipeline = RobotPosePipeline(
                device=args.device, image_dir=args.image_dir, output_dir=output_dir,
                enable_static_hold=not args.disable_static_hold,
            )
            stack.callback(pipeline.close)
            # Register cleanup before open(), which can partially acquire resources.
            stack.callback(source.close)
            source.open()
            predictions_file = stack.enter_context(predictions_path.open("w", encoding="utf-8"))
            keypoints_file = (
                stack.enter_context(keypoints_path.open("w", encoding="utf-8"))
                if args.save_keypoints else None
            )
            if controller is not None:
                # Read terminal keys independently of camera/inference and startup waits.
                stack.enter_context(TerminalExitKeys(controller.request_stand_down))
                # Last entered, first closed: stop the dog before camera/file cleanup.
                stack.enter_context(controller)
            while not args.max_frames or processed < args.max_frames:
                if controller is not None:
                    if controller.stand_down_requested:
                        break
                    controller.check_health()
                frame_time = time.monotonic()
                packet = source.read()
                if packet is None:
                    break
                if controller is not None and controller.stand_down_requested:
                    break

                output = pipeline.process_frame(
                    packet.color_bgr,
                    frame_index=packet.frame_index,
                    timestamp=packet.timestamp_ms / 1000.0,
                    depth_mm=packet.depth_mm,
                    intrinsics=packet.intrinsics,
                )
                pose_result = output["pose_result"]
                result = output["result"]
                command = output["command"]
                if controller is not None:
                    controller.update(
                        command, frame_time=frame_time,
                        has_pose=bool(pose_result.get("has_pose", False)),
                    )
                timing = output["timing"]
                total_inference_ms += timing["total_ms"]
                processed += 1
                pose_frames += int(pose_result.get("has_pose", False))
                processing_fps = 1000.0 / max(timing["total_ms"], 1e-6)

                _write_jsonl(
                    predictions_file,
                    {**result, "command": command, "timing": timing,
                     "robot_output": None if controller is None else controller.snapshot()},
                )
                if keypoints_file is not None:
                    _write_jsonl(keypoints_file, pose_result)

                if args.display or not args.no_video:
                    rendered = draw_pose_result(
                        packet.color_bgr,
                        pose_result,
                        result,
                        command,
                        processing_fps,
                    )
                    bbox = pose_result.get("bbox")
                    if bbox is not None:
                        x1, y1, x2, y2 = map(int, bbox)
                        cv2.rectangle(rendered, (x1, y1), (x2, y2), (255, 160, 0), 2)
                    if not args.no_video:
                        if writer is None:
                            writer = _create_writer(video_path, rendered, source.fps)
                        writer.write(rendered)
                    if args.display:
                        cv2.imshow(DISPLAY_WINDOW_NAME, rendered)
                        if cv2.waitKey(1) & 0xFF in (ord("2"), ord("q"), ord("Q"), 27):
                            if controller is not None:
                                controller.request_stand_down()
                            break

                if processed % 30 == 0:
                    status = "" if controller is None else f" robot={controller.snapshot()}"
                    print(f"processed={processed} label={result['label']} fps={processing_fps:.1f}{status}")
            if controller is not None:
                controller.check_health()
    except StandDownRequested:
        print("Stopped by stand-down key during startup")
    except KeyboardInterrupt:
        print("Stopped by user")
    finally:
        if writer is not None:
            writer.release()
        if args.display:
            cv2.destroyAllWindows()

    elapsed = time.perf_counter() - wall_start
    summary = {
        "source": args.source,
        "robot_mode": args.robot,
        "robot_state_feedback": None if args.robot == "off" else (
            "disabled" if args.no_state_feedback else "required"
        ),
        "robot_stand_only": None if args.robot == "off" else args.stand_only,
        "output_dir": str(output_dir),
        "output_video": None if args.no_video else str(video_path),
        "predictions": str(predictions_path),
        "keypoints": str(keypoints_path) if args.save_keypoints else None,
        "processed_frames": processed,
        "pose_frames": pose_frames,
        "average_inference_ms": total_inference_ms / processed if processed else 0.0,
        "inference_fps": processed * 1000.0 / total_inference_ms if total_inference_ms else 0.0,
        "end_to_end_fps": processed / elapsed if elapsed else 0.0,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


def _create_source(args):
    if args.source == "db3":
        if not args.input:
            raise ValueError("--input is required when --source=db3")
        path = Path(args.input).resolve()
        return DB3ColorSource(path, topic=args.topic), path.stem
    return RealSenseColorSource(args.width, args.height, args.fps, args.serial), "realsense_live"


def _output_dir(output_dir, source_name):
    if output_dir:
        return Path(output_dir).resolve()
    session = datetime.now().strftime("%Y%m%d_%H%M%S") if source_name == "realsense_live" else source_name
    return DEFAULT_OUTPUT_ROOT / session


def _create_writer(path, frame, fps):
    import cv2

    height, width = frame.shape[:2]
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        float(fps) if fps > 0 else float(DEFAULT_FPS),
        (width, height),
    )
    if not writer.isOpened():
        raise RuntimeError(f"Failed to create output video: {path}")
    return writer


def _write_jsonl(file_obj, value):
    file_obj.write(json.dumps(value, ensure_ascii=False) + "\n")


def main():
    """功能：执行命令行姿态测试。

    输入：命令行参数。
    输出：无，结果写入指定目录并打印汇总。
    """
    args = parse_args()

    def terminate(signum, frame):
        raise KeyboardInterrupt

    previous = signal.signal(signal.SIGTERM, terminate)
    try:
        run(args)
    finally:
        signal.signal(signal.SIGTERM, previous)


if __name__ == "__main__":
    main()
