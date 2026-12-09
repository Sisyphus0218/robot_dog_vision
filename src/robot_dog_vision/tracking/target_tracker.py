from dataclasses import dataclass

import torch
from tqdm import tqdm

from robot_dog_vision.feature import FeatureMemory
from robot_dog_vision.utils import BBox

from .person_tracker import TrackedPerson


@dataclass(frozen=True)
class TargetTrackerConfig:
    reid_search_threshold: float = 0.65
    reid_keep_threshold: float = 0.55

    reid_validation_interval: int = 15
    reid_validation_tolerance: int = 2

    max_overlap_iou: float = 0.2


class TargetTracker:
    def __init__(
        self,
        target_feature_memory: FeatureMemory,
        config: TargetTrackerConfig | None = None,
        enable_reid: bool = True,
    ) -> None:
        self.target_feature_memory = target_feature_memory
        self.enable_reid = enable_reid

        if config is None:
            config = TargetTrackerConfig()

        # ReID parameters.
        self.state = "SEARCHING"
        self.target_id: int | None = None
        self.reid_validation_failures = 0

        self.reid_search_threshold = config.reid_search_threshold
        self.reid_keep_threshold = config.reid_keep_threshold

        self.reid_validation_interval = config.reid_validation_interval
        self.reid_validation_tolerance = config.reid_validation_tolerance

        self.max_overlap_iou = config.max_overlap_iou

    def reset(self) -> None:
        """Reset state for a new tracking source."""
        self.state = "SEARCHING"
        self.target_id = None
        self.reid_validation_failures = 0
        self.target_feature_memory.clear_short_term_memory()

    def update_feature_memory(
        self,
        target: TrackedPerson,
        other_persons: list[TrackedPerson],
    ) -> None:
        is_target_clean = True

        for person in other_persons:
            iou = target.bbox.iou(person.bbox)
            if iou >= self.max_overlap_iou:
                is_target_clean = False

        if is_target_clean:
            target_feature = target.feature.unsqueeze(0)
            self.target_feature_memory.add_short_term_memory(target_feature)

    def find_best_candidate(self, features: torch.Tensor) -> tuple[int | None, float]:
        scores = self.target_feature_memory.calculate_similarity_scores(features)
        best_index = int(torch.argmax(scores).item())
        best_score = float(scores[best_index].item())

        if best_score < self.reid_search_threshold:
            return None, best_score

        return best_index, best_score

    def search_target(
        self,
        tracked_persons: list[TrackedPerson],
        frame_index: int,
    ) -> TrackedPerson | None:
        if not tracked_persons:
            return None

        # Search for the target.
        features = torch.stack([p.feature for p in tracked_persons], dim=0)
        best_index, best_score = self.find_best_candidate(features.detach())

        # No target found.
        if best_index is None:
            tqdm.write(
                f"Frame {frame_index}: no candidate passed the ReID threshold, "
                f"best score: {best_score:.4f}"
            )
            return None

        # Target found.
        target = tracked_persons[best_index]
        self.state = "TRACKING"
        self.target_id = target.id
        self.reid_validation_failures = 0

        tqdm.write(
            f"Frame {frame_index}: target confirmed, "
            f"track id={self.target_id}, "
            f"ReID score={best_score:.4f}"
        )

        return target

    def track_target(
        self,
        tracked_persons: list[TrackedPerson],
        frame_index: int,
    ) -> TrackedPerson | None:
        """Follow the locked ID and periodically validate its appearance."""
        # Search target by ID.
        target = None
        other_persons: list[TrackedPerson] = []
        for person in tracked_persons:
            if person.id == self.target_id:
                target = person
            else:
                other_persons.append(person)

        # Target missing.
        if target is None:
            tqdm.write(f"Frame {frame_index}: target ID missing, switch to SEARCHING")
            self.state = "SEARCHING"
            self.target_id = None
            self.reid_validation_failures = 0
            return self.search_target(tracked_persons, frame_index)

        # Skip validation.
        if frame_index % self.reid_validation_interval != 0:
            return target

        # Validate target.
        target_features = target.feature.unsqueeze(0)
        scores = self.target_feature_memory.calculate_similarity_scores(
            query_features=target_features,
            top_k=3,
        )
        score = float(scores[0].item())

        if score >= self.reid_keep_threshold:
            self.reid_validation_failures = 0
            self.update_feature_memory(target, other_persons=other_persons)
            return target

        # Validation failed.
        self.reid_validation_failures += 1
        if self.reid_validation_failures < self.reid_validation_tolerance:
            return target

        # Too many consecutive failures; switch back to SEARCHING.
        tqdm.write(
            f"Frame {frame_index}: locked ID failed ReID validation, "
            f"track id={target.id}, "
            f"ReID score={score:.4f}"
        )
        self.state = "SEARCHING"
        self.target_id = None
        self.reid_validation_failures = 0
        return self.search_target(
            tracked_persons=tracked_persons,
            frame_index=frame_index,
        )

    def update_target_state(
        self,
        tracked_persons: list[TrackedPerson],
        frame_index: int,
    ) -> TrackedPerson | None:
        """
        SEARCHING:
            Look at all detected people and select the one that best matches
            the registered target.

        TRACKING:
            Follow the selected person's track ID and periodically check that
            their appearance still matches the registered target.
        """
        if self.state == "SEARCHING":
            return self.search_target(tracked_persons, frame_index)
        elif self.state == "TRACKING":
            return self.track_target(tracked_persons, frame_index)
        raise RuntimeError(f"Unknown tracking state: {self.state}")

    def track(
        self,
        tracked_persons: list[TrackedPerson],
        frame_index: int,
    ) -> BBox | None:
        """Update tracking state and return the target box, or None if absent."""
        if not self.enable_reid:
            if not tracked_persons:
                self.state = "SEARCHING"
                self.target_id = None
                return None

            target = max(tracked_persons, key=lambda person: person.confidence)
            self.state = "TRACKING"
            self.target_id = target.id
            return target.bbox

        target = self.update_target_state(
            tracked_persons=tracked_persons,
            frame_index=frame_index,
        )

        return target.bbox if target is not None else None
