"""Offline RGB-D geometry tests; no camera, models or SDK required."""
import unittest
from types import SimpleNamespace
import numpy as np
from robot_dog_vision.source.nk_color_source import (
    DB3ColorSource, _align_depth_mm, _depth_image_mm,
    _parse_camera, _parse_transform,
)


class RGBDTests(unittest.TestCase):
    def test_identity_and_invalid_depth(self):
        depth = np.array([[1000, 0], [np.nan, 2000]], dtype=np.float32)
        result = _align_depth_mm(depth, np.eye(3), np.eye(3),
                                 np.eye(3), np.zeros(3), (2, 2))
        np.testing.assert_array_equal(result, [[1000, 0], [0, 2000]])

    def test_translation_and_color_z(self):
        depth = np.array([[1000]], dtype=np.float32)
        result = _align_depth_mm(depth, np.eye(3), np.eye(3),
                                 np.eye(3), np.array([2., 0., 1.]), (1, 3))
        np.testing.assert_array_equal(result, [[0, 2000, 0]])

    def test_nearest_surface_wins_and_behind_camera_is_removed(self):
        color_k = np.diag([.1, 1., 1.])
        depth = np.array([[2000, 1000]], dtype=np.float32)
        result = _align_depth_mm(depth, np.eye(3), color_k,
                                 np.eye(3), np.zeros(3), (1, 1))
        self.assertEqual(result[0, 0], 1000)
        result = _align_depth_mm(depth, np.eye(3), color_k,
                                 np.eye(3), np.array([0., 0., -3.]), (1, 1))
        self.assertEqual(result[0, 0], 0)

    def test_big_endian_and_padded_rows(self):
        message = SimpleNamespace(encoding="mono16", height=1, width=2, step=6,
                                  is_bigendian=True,
                                  data=np.array([1, 1000, 99], dtype=">u2").tobytes())
        np.testing.assert_array_equal(_depth_image_mm(message, .002), [[2, 2000]])

    def test_column_major_rotation(self):
        rotation, translation = _parse_transform(
            "rotation=0,1,0,-1,0,0,0,0,1;translation=1,2,3")
        np.testing.assert_array_equal(rotation @ [1, 0, 0], [0, 1, 0])
        np.testing.assert_array_equal(translation, [1, 2, 3])

    def test_reject_unsupported_distortion(self):
        with self.assertRaisesRegex(ValueError, "distortion"):
            _parse_camera("width=2;height=2;fx=1;fy=1;ppx=0;ppy=0;coeffs=0.1,0,0,0,0")

    def test_nearest_pair_and_timeout(self):
        from unittest.mock import Mock, patch
        source = DB3ColorSource.__new__(DB3ColorSource)
        source._depth_rows = [(0, 1), (30_000_000, 2)]
        source._depth_timestamps = [0, 30_000_000]
        source.max_depth_delta_ms = 20
        source._color_shape = source._depth_shape = (1, 1)
        source._depth_k = source.intrinsics = source._rotation = np.eye(3)
        source._translation = np.zeros(3)
        source._depth_scale = .001
        source._connection = Mock()
        source._connection.execute.return_value.fetchone.return_value = (b"fake",)
        source._typestore = Mock()
        with patch("robot_dog_vision.source.nk_color_source._depth_image_mm",
                   return_value=np.array([[1000]], dtype=np.float32)):
            self.assertEqual(source._read_aligned_depth(29_000_000, (1, 1))[0, 0], 1000)
            self.assertEqual(source._connection.execute.call_args.args[1], (2,))
            self.assertIsNone(source._read_aligned_depth(51_000_000, (1, 1)))
            self.assertIsNotNone(source._read_aligned_depth(50_000_000, (1, 1)))


if __name__ == "__main__":
    unittest.main()
