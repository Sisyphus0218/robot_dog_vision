import argparse
from pathlib import Path

import numpy as np

from robot_dog_vision import ControlMode, RobotDogVision, register
from robot_dog_vision.feature import FeatureMemory
from robot_dog_vision.follow_controller import RobotHardwareConfig
from robot_dog_vision.source import VideoFileSource
from robot_dog_vision.utils import FPSMeter
from robot_dog_vision.visualization import VisionVisualizer


def parse_args():
    parser = argparse.ArgumentParser(
        description="Test RobotDogVision with a color video."
    )
    parser.add_argument(
        "--video",
        type=Path,
        required=True,
        help="Path to the input video.",
    )
    parser.add_argument(
        "--image-dir",
        type=Path,
        default=None,
        help="Target registration images (required when ReID is enabled).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory used to save registration and visualization results.",
    )
    parser.add_argument(
        "--mode",
        choices=("human_follow", "pose_recognition"),
        default="human_follow",
        help="Control mode.",
    )
    parser.add_argument(
        "--reid",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable or disable person ReID.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Inference device.",
    )
    args = parser.parse_args()
    if args.reid and args.image_dir is None:
        parser.error("--image-dir is required when ReID is enabled")
    return args


def test_video(
    video_path: str | Path,
    image_dir: str | Path | None,
    output_dir: str | Path,
    mode: ControlMode = ControlMode.HUMAN_FOLLOW,
    enable_reid: bool = True,
    device: str = "cuda",
) -> None:
    if enable_reid:
        if image_dir is None:
            raise ValueError("ReID requires image_dir")
        target_feature_memory = register(
            image_dir=image_dir,
            output_dir=output_dir,
            device=device,
        )
    else:
        target_feature_memory = FeatureMemory(
            feature_dim=512,
            short_term_capacity=100,
            long_term_capacity=500,
            device=device,
        )

    source = VideoFileSource(
        name=Path(video_path).stem,
        video_path=video_path,
    )

    hardware = RobotHardwareConfig(
        camera_to_robot_rotation=np.eye(3, dtype=np.float64),
        camera_to_robot_translation_mm=np.zeros(3, dtype=np.float64),
        max_positive_x_speed_mps=1.0,
        max_negative_x_speed_mps=0.5,
        max_y_speed_mps=0.5,
        max_yaw_rate_radps=1.0,
        max_x_accel_mps2=1.0,
        max_y_accel_mps2=1.0,
        max_yaw_accel_radps2=1.0,
    )

    vision = RobotDogVision(
        target_feature_memory=target_feature_memory,
        hardware=hardware,
        intrinsics=source.intrinsics,
        device=device,
        enable_reid=enable_reid,
        mode=mode,
    )

    visualizer = VisionVisualizer(
        output_path=Path(output_dir) / "visualization.mp4",
        fps=source.fps,
    )

    fps_meter = FPSMeter(window_size=30)

    processed_frames = 0

    try:
        source.open()

        while True:
            frame = source.read()
            if frame is None:
                break

            with fps_meter:
                velocity_command = vision.process_frame(rgbd_frame=frame)

            target = vision.target
            visualizer.draw(
                frame_bgr=frame.color_bgr,
                target_bbox=target.bbox if target is not None else None,
                pose=target.pose if target is not None else None,
                tracking_state=vision.target_tracker.state,
                mode=vision.mode.value,
                target_position=vision.target_position,
                action_result=(
                    vision.action_adapter.last_result
                    if mode is ControlMode.POSE_RECOGNITION
                    else None
                ),
                velocity_command=velocity_command,
            )
            visualizer.save()

            print(
                f"frame={frame.frame_index}, "
                f"fps={fps_meter.fps:.2f}, "
                f"latency={fps_meter.latency_ms:.1f} ms, "
                f"state={vision.target_tracker.state}, "
                f"command=({velocity_command.vx:.3f}, "
                f"{velocity_command.vy:.3f}, "
                f"{velocity_command.vyaw:.3f}), "
                f"valid={velocity_command.valid}"
            )

            processed_frames += 1

            # if visualizer.show():
            #     break
    finally:
        source.close()
        visualizer.close()

    assert processed_frames > 0


if __name__ == "__main__":
    args = parse_args()
    test_video(
        video_path=args.video,
        image_dir=args.image_dir,
        output_dir=args.output_dir,
        device=args.device,
        enable_reid=args.reid,
        mode=ControlMode(args.mode),
    )
    print("Video RobotDogVision test passed.")
