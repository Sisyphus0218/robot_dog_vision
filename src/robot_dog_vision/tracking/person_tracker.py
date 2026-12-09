from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from boxmot import BotSort, BotSortConfig
from boxmot.structures import Boxes, Detections, Frame
from ultralytics import YOLO

from robot_dog_vision.feature import FeatureExtractor
from robot_dog_vision.pose import Keypoint2D, build_pose_keypoints
from robot_dog_vision.utils import BBox


@dataclass(frozen=True)
class TrackedPerson:
    id: int
    bbox: BBox
    pose: dict[str, Keypoint2D]
    confidence: float
    feature: torch.Tensor


class PersonTracker:
    def __init__(
        self,
        detector_path: str | Path,
        feature_extractor: FeatureExtractor,
        confidence: float = 0.25,
        image_size: int = 512,
        device: str = "cuda",
    ):
        self.detector_path = Path(detector_path)
        self.confidence = confidence
        self.image_size = image_size
        self.device = device
        self.frame_index = 0

        self._detector = YOLO(self.detector_path)
        self._feature_extractor = feature_extractor
        self._tracker = BotSort(
            config=BotSortConfig(
                det_thresh=self.confidence,
                track_high_thresh=0.35,
                new_track_thresh=0.35,
            ),
            reid=self._feature_extractor.encoder,
        )

    def track(self, frame: np.ndarray) -> list[TrackedPerson]:
        self.frame_index += 1
        sample_id = f"frame_{self.frame_index}"

        # Detect.
        result = self._detector.predict(
            source=frame,
            classes=[0],
            conf=self.confidence,
            imgsz=self.image_size,
            device=self.device,
            stream=False,
            verbose=False,
        )[0]

        boxes = result.boxes
        kpts = result.keypoints
        if boxes is None or len(boxes) == 0:
            xyxy = torch.empty((0, 4), dtype=torch.float32)
            scores = torch.empty(0, dtype=torch.float32)
            class_ids = torch.empty(0, dtype=torch.int64)
            kpts_xy = None
            kpts_conf = None
        else:
            xyxy = boxes.xyxy.detach().cpu().to(torch.float32)
            scores = boxes.conf.detach().cpu().to(torch.float32)
            class_ids = boxes.cls.detach().cpu().to(torch.int64)
            valid = (xyxy[:, 2] > xyxy[:, 0]) & (xyxy[:, 3] > xyxy[:, 1])
            xyxy, scores, class_ids = xyxy[valid], scores[valid], class_ids[valid]
            kpts_xy = kpts.xy.detach().cpu().numpy()[valid.numpy()]
            kpts_conf = kpts.conf.detach().cpu().numpy()[valid.numpy()]

        detections = Detections(
            geometry=Boxes(xyxy),
            scores=scores,
            class_ids=class_ids,
            sample_id=sample_id,
        )

        # Extract features.
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        boxmot_frame = Frame(
            image=torch.from_numpy(rgb).permute(2, 0, 1).contiguous(),
            sample_id=sample_id,
        )

        if len(detections) > 0:
            raw_embs = self._feature_extractor.encoder.encode(
                [boxmot_frame], [detections]
            )[0]
            embeddings = F.normalize(raw_embs, p=2, dim=1)
        else:
            embeddings = torch.empty(
                (0, self._feature_extractor.feature_dim), dtype=torch.float32
            )
        detections = detections.with_embeddings(embeddings)

        # Track.
        tracks = self._tracker.update(detections, boxmot_frame)
        if len(tracks) == 0:
            return []

        frame_height, frame_width = frame.shape[:2]
        track_boxes = tracks.geometry.values.numpy()
        track_ids = tracks.track_ids.tolist()
        track_scores = tracks.scores.tolist()
        det_indices = tracks.detection_indices.tolist()

        tracked_persons: list[TrackedPerson] = []
        for box, track_id, conf, det_idx in zip(
            track_boxes, track_ids, track_scores, det_indices
        ):
            x1, y1, x2, y2 = np.rint(box).astype(int)
            x1 = int(np.clip(x1, 0, frame_width))
            y1 = int(np.clip(y1, 0, frame_height))
            x2 = int(np.clip(x2, 0, frame_width))
            y2 = int(np.clip(y2, 0, frame_height))
            if x2 <= x1 or y2 <= y1 or det_idx < 0:
                continue

            tracked_persons.append(
                TrackedPerson(
                    id=int(track_id),
                    bbox=BBox(x1, y1, x2, y2),
                    pose=build_pose_keypoints(
                        kpts_xy[det_idx], kpts_conf[det_idx], frame_width, frame_height
                    ),
                    confidence=float(conf),
                    feature=embeddings[det_idx],
                )
            )

        return tracked_persons
