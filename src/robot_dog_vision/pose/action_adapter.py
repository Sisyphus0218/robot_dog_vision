"""Bridge upstream full-image pixel landmarks to the tested NK action rules."""

from robot_dog_vision.follow_controller import VelocityCommand

from .nk_actions.pose_command_mapper import map_pose_to_velocity
from .nk_actions.pose_recognizer import PoseRecognizer


class ActionAdapter:
    def __init__(self, enable_static_hold=True):
        self.enable_static_hold = enable_static_hold
        self.recognizer = PoseRecognizer(enable_static_hold=enable_static_hold)
        self.last_input = None
        self.last_result = None
        self._track_id = None

    def update(self, frame, pose, bbox, track_id=None):
        # Do not transfer a confirmed gesture or wave history to another person.
        if track_id is not None and track_id != self._track_id:
            self.recognizer = PoseRecognizer(enable_static_hold=self.enable_static_hold)
            self._track_id = track_id
        has_pose = bool(pose) and bbox is not None
        self.last_input = {
            "has_pose": has_pose,
            "keypoint_format": "coco_17",
            "keypoints": (
                [
                    {
                        "name": name,
                        "x": float(point.position_2d.u),
                        "y": float(point.position_2d.v),
                        "visibility": float(point.confidence),
                    }
                    for name, point in (pose or {}).items()
                ]
                if has_pose
                else []
            ),
            "bbox": (
                [float(bbox.x1), float(bbox.y1), float(bbox.x2), float(bbox.y2)]
                if bbox is not None
                else None
            ),
            "bbox_source": "target_tracker",
            "track_id": track_id,
            "frame_index": frame.frame_index,
            "timestamp": frame.timestamp_ms / 1000.0,
        }
        self.last_result = self.recognizer.recognize(self.last_input)
        command = map_pose_to_velocity(self.last_result)
        return VelocityCommand(
            vx=command["vx"],
            vy=command["vy"],
            vyaw=command["vyaw"],
            valid=command["valid"],
        )
