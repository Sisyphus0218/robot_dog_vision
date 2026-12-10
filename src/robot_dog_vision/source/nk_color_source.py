"""DB3 离线输入与 RealSense D435IF 实时输入。"""

from __future__ import annotations

import math
import sqlite3
from bisect import bisect_left
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np


DEFAULT_COLOR_TOPIC = "/device_0/sensor_1/Color_0/image/data"
DEFAULT_WIDTH = 640
DEFAULT_HEIGHT = 480
DEFAULT_FPS = 30
REALSENSE_WAIT_TIMEOUT_MS = 5000


@dataclass(frozen=True)
class FramePacket:
    """统一输入帧，姿态模块只消费其中的彩色图像和时间信息。"""

    color_bgr: np.ndarray
    frame_index: int
    timestamp_ms: float
    depth_mm: np.ndarray | None = None
    intrinsics: np.ndarray | None = None


class DB3ColorSource:
    """Read color frames with optional calibrated, time-paired depth.

    Pair by recorded DB timestamps (same clock in this recording), allowing
    nearest-depth reuse within max_depth_delta_ms. Missing pairs return None.
    Supports the recording's String metadata and zero-distortion cameras.
    """

    def __init__(self, path, topic=DEFAULT_COLOR_TOPIC,
                 depth_topic="/device_0/sensor_0/Depth_0/image/data",
                 max_depth_delta_ms=20.0):
        """功能：保存 DB3 路径和待读取的彩色 topic。

        输入：path 为 .db3 文件；topic 为 sensor_msgs/Image topic。
        输出：DB3ColorSource 实例。
        """
        self.path = Path(path)
        self.topic = topic
        self.depth_topic = depth_topic
        self.max_depth_delta_ms = float(max_depth_delta_ms)
        if not math.isfinite(self.max_depth_delta_ms) or self.max_depth_delta_ms < 0:
            raise ValueError("max_depth_delta_ms must be finite and nonnegative")
        self.fps = self._estimate_fps()
        self._connection = None
        self._cursor = None
        self._message_type = None
        self._typestore = None
        self._frame_index = 0

    def open(self):
        """功能：打开数据库并准备顺序读取图像。

        输入：无。
        输出：当前输入源实例。
        """
        if not self.path.is_file():
            raise FileNotFoundError(f"DB3 not found: {self.path}")
        from rosbags.typesys import Stores, get_typestore

        self._connection = sqlite3.connect(self.path.resolve().as_uri() + "?mode=ro", uri=True)
        topic_row = self._connection.execute(
            "SELECT id, type FROM topics WHERE name = ?", (self.topic,)
        ).fetchone()
        if topic_row is None:
            raise ValueError(f"Color topic not found: {self.topic}")
        topic_id, self._message_type = topic_row
        if self._message_type != "sensor_msgs/msg/Image":
            raise ValueError(f"Unsupported topic type: {self._message_type}")
        self._typestore = get_typestore(Stores.ROS2_HUMBLE)
        try:
            self._prepare_depth()
        except BaseException:
            self.close()
            raise
        self._cursor = self._connection.execute(
            "SELECT timestamp, data FROM messages WHERE topic_id = ? ORDER BY timestamp",
            (topic_id,),
        )
        self._frame_index = 0
        return self

    def read(self):
        """功能：读取下一帧彩色图像。

        输入：无。
        输出：FramePacket；读取结束时返回 None。
        """
        if self._cursor is None:
            raise RuntimeError("DB3 source is not open")
        row = self._cursor.fetchone()
        if row is None:
            return None
        timestamp_ns, serialized = row
        message = self._typestore.deserialize_cdr(serialized, self._message_type)
        color = _image_to_bgr(message)
        packet = FramePacket(
            color_bgr=color,
            depth_mm=self._read_aligned_depth(timestamp_ns, color.shape[:2]),
            intrinsics=self.intrinsics,
            frame_index=self._frame_index,
            timestamp_ms=float(timestamp_ns) / 1e6,
        )
        self._frame_index += 1
        return packet

    def close(self):
        """功能：关闭 DB3 数据库连接。

        输入：无。
        输出：无。
        """
        if self._connection is not None:
            self._connection.close()
        self._connection = None
        self._cursor = None

    def _read_metadata(self, topic):
        row = self._connection.execute(
            "SELECT m.data, t.type FROM messages m JOIN topics t ON t.id=m.topic_id "
            "WHERE t.name=? ORDER BY m.timestamp LIMIT 1", (topic,),
        ).fetchone()
        if row is None or row[1] != "std_msgs/msg/String":
            raise ValueError(f"Missing or unsupported RGB-D calibration: {topic}")
        return self._typestore.deserialize_cdr(row[0], row[1]).data

    def _prepare_depth(self):
        row = self._connection.execute(
            "SELECT id, type FROM topics WHERE name=?", (self.depth_topic,),
        ).fetchone()
        self._depth_rows = []
        self._depth_timestamps = []
        self.intrinsics = None
        if row is None:
            return  # Color-only recordings remain supported.
        if row[1] != "sensor_msgs/msg/Image":
            raise ValueError(f"Unsupported depth topic type: {row[1]}")
        self._depth_rows = self._connection.execute(
            "SELECT timestamp, id FROM messages WHERE topic_id=? ORDER BY timestamp, id",
            (row[0],),
        ).fetchall()
        self._depth_timestamps = [row[0] for row in self._depth_rows]
        if not self._depth_rows:
            return
        depth_root = self.depth_topic.removesuffix("/image/data")
        color_root = self.topic.removesuffix("/image/data")
        self._depth_k, self._depth_shape = _parse_camera(
            self._read_metadata(depth_root + "/camera_info"))
        self.intrinsics, self._color_shape = _parse_camera(
            self._read_metadata(color_root + "/camera_info"))
        self._depth_scale = float(self._read_metadata(
            depth_root.rsplit("/", 1)[0] + "/option/Depth_Units/value"))
        if not math.isfinite(self._depth_scale) or self._depth_scale <= 0:
            raise ValueError("Invalid DB3 depth scale")
        # ref_0 transforms map the common reference frame TO each stream.
        rd, td = _parse_transform(self._read_metadata(depth_root + "/tf/ref_0"))
        rc, tc = _parse_transform(self._read_metadata(color_root + "/tf/ref_0"))
        self._rotation = rc @ rd.T
        self._translation = tc - self._rotation @ td

    def _read_aligned_depth(self, timestamp_ns, color_shape):
        if not self._depth_rows:
            return None
        if color_shape != self._color_shape:
            raise ValueError("Color frame size differs from DB3 calibration")
        index = bisect_left(self._depth_timestamps, timestamp_ns)
        candidates = [i for i in (index - 1, index) if 0 <= i < len(self._depth_rows)]
        nearest = min(candidates, key=lambda i: abs(self._depth_timestamps[i] - timestamp_ns))
        depth_time, message_id = self._depth_rows[nearest]
        if abs(depth_time - timestamp_ns) > self.max_depth_delta_ms * 1e6:
            return None
        data = self._connection.execute(
            "SELECT data FROM messages WHERE id=?", (message_id,),
        ).fetchone()[0]
        message = self._typestore.deserialize_cdr(data, "sensor_msgs/msg/Image")
        depth = _depth_image_mm(message, self._depth_scale)
        if depth.shape != self._depth_shape:
            raise ValueError("Depth frame size differs from DB3 calibration")
        return _align_depth_mm(depth, self._depth_k, self.intrinsics,
                               self._rotation, self._translation, color_shape)

    def _estimate_fps(self):
        import numpy as np

        if not self.path.is_file():
            return float(DEFAULT_FPS)
        with sqlite3.connect(self.path.resolve().as_uri() + "?mode=ro", uri=True) as connection:
            topic_row = connection.execute(
                "SELECT id FROM topics WHERE name = ?", (self.topic,)
            ).fetchone()
            if topic_row is None:
                return float(DEFAULT_FPS)
            rows = connection.execute(
                "SELECT timestamp FROM messages WHERE topic_id = ? ORDER BY timestamp LIMIT 120",
                (topic_row[0],),
            ).fetchall()
        timestamps = np.asarray([row[0] for row in rows], dtype=np.int64)
        if timestamps.size < 2:
            return float(DEFAULT_FPS)
        intervals = np.diff(timestamps) / 1e9
        intervals = intervals[(intervals > 0.0) & (intervals < 1.0)]
        return float(1.0 / np.median(intervals)) if intervals.size else float(DEFAULT_FPS)

    def __enter__(self):
        return self.open()

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()


class RealSenseColorSource:
    """通过 pyrealsense2 读取 D435IF 实时彩色流。"""

    def __init__(self, width=DEFAULT_WIDTH, height=DEFAULT_HEIGHT, fps=DEFAULT_FPS, serial=None):
        """功能：保存 RealSense 彩色流配置。

        输入：width、height、fps 为流参数；serial 用于选择指定相机。
        输出：RealSenseColorSource 实例。
        """
        self.width = int(width)
        self.height = int(height)
        self.fps = float(fps)
        self.serial = serial
        self._align = None
        self._depth_scale = None
        self._rs = None
        self._pipeline = None
        self._frame_index = 0

    def open(self):
        """功能：启动 D435IF 彩色流。

        输入：无。
        输出：当前输入源实例。
        """
        try:
            import pyrealsense2 as rs
        except ImportError as error:
            raise RuntimeError("pyrealsense2 is required for RealSense camera input") from error
        self._rs = rs
        pipeline = rs.pipeline()
        config = rs.config()
        if self.serial:
            config.enable_device(self.serial)
        config.enable_stream(
            rs.stream.color,
            self.width,
            self.height,
            rs.format.bgr8,
            int(self.fps),
        )
        config.enable_stream(
            rs.stream.depth, self.width, self.height, rs.format.z16, int(self.fps),
        )
        profile = pipeline.start(config)
        self._pipeline = pipeline
        try:
            self._depth_scale = profile.get_device().first_depth_sensor().get_depth_scale()
            self._align = rs.align(rs.stream.color)
        except BaseException:
            self.close()
            raise
        self._frame_index = 0
        return self

    def read(self):
        """功能：等待并读取下一帧 RealSense 彩色图像。

        输入：无。
        输出：FramePacket；暂时未获得彩色帧时返回 None。
        """
        import numpy as np

        if self._pipeline is None:
            raise RuntimeError("RealSense source is not open")
        frames = self._pipeline.wait_for_frames(REALSENSE_WAIT_TIMEOUT_MS)
        frames = self._align.process(frames)
        color_frame = frames.get_color_frame()
        depth_frame = frames.get_depth_frame()
        if not color_frame:
            return None
        depth_mm = None
        intrinsics = None
        if depth_frame:
            depth_mm = (
                np.asanyarray(depth_frame.get_data()).astype(np.float32)
                * self._depth_scale * 1000.0
            )
            camera = depth_frame.profile.as_video_stream_profile().get_intrinsics()
            intrinsics = np.asarray(
                [[camera.fx, 0.0, camera.ppx],
                 [0.0, camera.fy, camera.ppy],
                 [0.0, 0.0, 1.0]], dtype=np.float32,
            )
        packet = FramePacket(
            color_bgr=np.asanyarray(color_frame.get_data()).copy(),
            depth_mm=depth_mm,
            intrinsics=intrinsics,
            frame_index=self._frame_index,
            timestamp_ms=float(color_frame.get_timestamp()),
        )
        self._frame_index += 1
        return packet

    def close(self):
        """功能：停止 RealSense 数据流。

        输入：无。
        输出：无。
        """
        if self._pipeline is not None:
            self._pipeline.stop()
        self._pipeline = None

    def __enter__(self):
        return self.open()

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()


def _image_to_bgr(message):
    import cv2
    import numpy as np

    height, width = int(message.height), int(message.width)
    encoding = message.encoding.lower()
    channels = {"rgb8": 3, "bgr8": 3, "rgba8": 4, "bgra8": 4, "mono8": 1}.get(encoding)
    if channels is None:
        raise ValueError(f"Unsupported color encoding: {message.encoding}")
    raw = np.asarray(message.data, dtype=np.uint8).reshape(height, int(message.step))
    pixels = raw[:, : width * channels]
    if channels == 1:
        return cv2.cvtColor(pixels.reshape(height, width), cv2.COLOR_GRAY2BGR)
    image = pixels.reshape(height, width, channels)
    conversions = {
        "rgb8": cv2.COLOR_RGB2BGR,
        "rgba8": cv2.COLOR_RGBA2BGR,
        "bgra8": cv2.COLOR_BGRA2BGR,
    }
    return cv2.cvtColor(image, conversions[encoding]) if encoding in conversions else image.copy()



def _parse_fields(value):
    return dict(part.split("=", 1) for part in value.split(";") if part)


def _parse_camera(value):
    import numpy as np

    fields = _parse_fields(value)
    matrix = np.asarray([
        [float(fields["fx"]), 0.0, float(fields["ppx"])],
        [0.0, float(fields["fy"]), float(fields["ppy"])],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)
    shape = (int(fields["height"]), int(fields["width"]))
    coefficients = np.asarray([float(x) for x in fields["coeffs"].split(",")])
    if (not np.isfinite(matrix).all() or matrix[0, 0] <= 0
            or matrix[1, 1] <= 0 or min(shape) <= 0):
        raise ValueError("Invalid DB3 camera calibration")
    # This recording has zero distortion. Do not silently treat other models as pinhole.
    if not np.isfinite(coefficients).all() or np.any(coefficients != 0):
        raise ValueError("DB3 alignment currently requires zero distortion coefficients")
    return matrix, shape


def _parse_transform(value):
    import numpy as np

    fields = _parse_fields(value)
    # RealSense rs2_extrinsics stores rotation in column-major order.
    rotation = np.asarray([float(x) for x in fields["rotation"].split(",")]).reshape(3, 3, order="F")
    translation = np.asarray([float(x) for x in fields["translation"].split(",")])
    if (translation.shape != (3,) or not np.isfinite(translation).all()
            or not np.isfinite(rotation).all()
            or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-4)
            or not np.isclose(np.linalg.det(rotation), 1.0, atol=1e-4)):
        raise ValueError("Invalid DB3 extrinsics")
    return rotation, translation


def _depth_image_mm(message, depth_scale):
    import numpy as np

    if message.encoding.lower() not in ("mono16", "16uc1"):
        raise ValueError(f"Unsupported depth encoding: {message.encoding}")
    height, width, step = int(message.height), int(message.width), int(message.step)
    if step < width * 2 or step % 2:
        raise ValueError("Invalid depth row stride")
    dtype = np.dtype(">u2" if message.is_bigendian else "<u2")
    raw = np.frombuffer(message.data, dtype=dtype).reshape(height, step // 2)
    return raw[:, :width].astype(np.float32) * depth_scale * 1000.0


def _align_depth_mm(depth_mm, depth_k, color_k, rotation, translation, color_shape):
    """Project depth pixel centers into color pixels; holes stay zero, nearest Z wins."""
    import numpy as np

    v, u = np.nonzero(np.isfinite(depth_mm) & (depth_mm > 0))
    z = depth_mm[v, u].astype(np.float64) / 1000.0
    points = np.vstack(((u - depth_k[0, 2]) * z / depth_k[0, 0],
                        (v - depth_k[1, 2]) * z / depth_k[1, 1], z))
    points = rotation @ points + translation[:, None]
    points = points[:, np.isfinite(points).all(axis=0) & (points[2] > 0)]
    x = points[0] / points[2] * color_k[0, 0] + color_k[0, 2]
    y = points[1] / points[2] * color_k[1, 1] + color_k[1, 2]
    height, width = color_shape
    inside = (x >= -0.5) & (x < width - 0.5) & (y >= -0.5) & (y < height - 0.5)
    u = np.floor(x[inside] + 0.5).astype(np.int64)
    v = np.floor(y[inside] + 0.5).astype(np.int64)
    output = np.full(height * width, np.inf, dtype=np.float32)
    np.minimum.at(output, v * width + u, points[2, inside] * 1000.0)
    output[~np.isfinite(output)] = 0.0
    return output.reshape(color_shape)
