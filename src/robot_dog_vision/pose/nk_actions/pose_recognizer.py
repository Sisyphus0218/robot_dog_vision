import math

from .pose_stability import StaticHoldMixin
from .recognition_utils import (
    ARMS_CROSS_DISTANCE_SCORE_RANGE,
    ARMS_CROSS_DISTANCE_THRESHOLD,
    FINAL_CONFIDENCE_THRESHOLD,
    MIN_QUALITY_SCORE,
    POINT_ARM_ANGLE_SCORE_RANGE,
    POINT_ARM_ANGLE_THRESHOLD,
    POINT_HORIZONTAL_SCORE_RANGE,
    POINT_HORIZONTAL_THRESHOLD,
    RAISE_HAND_MARGIN_SCORE_RANGE,
    RAISE_HAND_MARGIN_THRESHOLD,
    SMOOTHING_ALPHA,
    SQUAT_KNEE_ANGLE_SCORE_RANGE,
    SQUAT_KNEE_ANGLE_THRESHOLD,
    VISIBILITY_THRESHOLD,
    WAVE_AMPLITUDE_THRESHOLD,
    WAVE_HAND_HEIGHT_THRESHOLD,
    WAVE_MAX_GAP_SECONDS,
    WAVE_MAX_SECONDS,
    WAVE_MAX_STEP,
    WAVE_MIN_SECONDS,
    WAVE_RAISE_SECONDS,
    WAVE_VISIBILITY_THRESHOLD,
    angle_degrees,
    clamp,
    distance,
    score_above,
    score_below,
)


class PoseRecognizer(StaticHoldMixin):

    def __init__(self, enable_static_hold=True):

        self.wave_states = {}
        self.smoothed_points = {}
        self.enable_static_hold = enable_static_hold
        self.pending_static_label = None
        self.pending_static_start = 0.0
        self.pending_static_last_seen = 0.0
        self.pending_static_confidence = 0.0
        self.pending_static_confirmed = False

    def recognize(self, pose_result):

        if not pose_result.get("has_pose"):
            self.wave_states.clear()
            return self._apply_static_hold(self._unknown("no_pose", pose_result, 0.0))

        frame_data = self._preprocess(pose_result)
        quality = frame_data["quality_score"]
        if quality < MIN_QUALITY_SCORE:
            self.wave_states.clear()
            return self._apply_static_hold(
                self._unknown("low_keypoint_quality", pose_result, quality)
            )

        candidates = self._detect_static(frame_data)
        wave = self._detect_wave(frame_data)
        if wave:
            candidates.append(wave)
        raw_result = self._fuse(candidates, frame_data)
        raw_result.update(
            {
                "frame_index": pose_result.get("frame_index", 0),
                "timestamp": pose_result.get("timestamp", 0.0),
                "track_id": pose_result.get("track_id", 0),
                "quality_score": quality,
            }
        )
        return self._apply_static_hold(raw_result)

    def _preprocess(self, pose_result):
        points = {}
        for name, point in {
            p["name"]: dict(p) for p in pose_result["keypoints"]
        }.items():
            prev = self.smoothed_points.get(name)
            sx = (
                point["x"]
                if prev is None
                else SMOOTHING_ALPHA * point["x"] + (1 - SMOOTHING_ALPHA) * prev["x"]
            )
            sy = (
                point["y"]
                if prev is None
                else SMOOTHING_ALPHA * point["y"] + (1 - SMOOTHING_ALPHA) * prev["y"]
            )
            self.smoothed_points[name] = {"x": sx, "y": sy}
            point.update({"sx": sx, "sy": sy})
            points[name] = point

        cx, cy = self._body_center(points)
        scale = max(self._body_scale(points, pose_result.get("bbox")), 1.0)
        for point in points.values():
            point["nx"] = (point["sx"] - cx) / scale
            point["ny"] = (point["sy"] - cy) / scale

        return {
            "points": points,
            "scale": scale,
            "quality_score": self._quality_score(points),
            "frame_index": pose_result.get("frame_index", 0),
            "timestamp": pose_result.get("timestamp", 0.0),
        }

    def _detect_static(self, frame_data):
        rules = [
            self._arms_cross,
            self._raise_hand,
            self._squat,
            self._point_left,
            self._point_right,
        ]
        return [
            candidate for rule in rules for candidate in [rule(frame_data)] if candidate
        ]

    def _raise_hand(self, frame_data):
        raised_hands = []
        points = frame_data["points"]
        for side in ("left", "right"):
            wrist, shoulder, elbow = (
                points.get(f"{side}_wrist"),
                points.get(f"{side}_shoulder"),
                points.get(f"{side}_elbow"),
            )
            if not self._visible(wrist, shoulder, elbow):
                continue
            # 举手要求手腕高于肩部，同时肘部不能比手腕更高，避免异常点误判。
            margin = shoulder["ny"] - wrist["ny"]
            score = score_above(
                margin, RAISE_HAND_MARGIN_THRESHOLD, RAISE_HAND_MARGIN_SCORE_RANGE
            )
            if elbow["ny"] > wrist["ny"] and score > 0:
                raised_hands.append((side, score))

        # 当前类别定义为“单手举手”，双手同时举起时交给 unknown 拒识，避免误触发单手指令。
        if len(raised_hands) != 1:
            return None
        side, score = raised_hands[0]
        return self._candidate(
            "raise_hand", score, "static_rule", f"single_{side}_hand_above_shoulder"
        )

    def _arms_cross(self, frame_data):
        p = frame_data["points"]
        lw, rw, ls, rs = (
            p.get("left_wrist"),
            p.get("right_wrist"),
            p.get("left_shoulder"),
            p.get("right_shoulder"),
        )
        if not self._visible(lw, rw, ls, rs):
            return None
        avg_dist = (distance(lw, rs) + distance(rw, ls)) / 2.0
        score = score_below(
            avg_dist, ARMS_CROSS_DISTANCE_THRESHOLD, ARMS_CROSS_DISTANCE_SCORE_RANGE
        )
        return (
            self._candidate(
                "arms_cross", score, "static_rule", "wrists_near_opposite_shoulders"
            )
            if score > 0
            else None
        )

    def _point_left(self, frame_data):
        return self._point_side(frame_data, "left")

    def _point_right(self, frame_data):
        return self._point_side(frame_data, "right")

    def _point_side(self, frame_data, side):
        p = frame_data["points"]
        shoulder, elbow, wrist = (
            p.get(f"{side}_shoulder"),
            p.get(f"{side}_elbow"),
            p.get(f"{side}_wrist"),
        )
        if not self._visible(shoulder, elbow, wrist):
            return None
        arm_angle = angle_degrees(shoulder, elbow, wrist)
        horizontal = wrist["nx"] - shoulder["nx"]
        if side == "right":
            horizontal = -horizontal
        angle_score = score_above(
            arm_angle, POINT_ARM_ANGLE_THRESHOLD, POINT_ARM_ANGLE_SCORE_RANGE
        )
        horizontal_score = score_above(
            horizontal, POINT_HORIZONTAL_THRESHOLD, POINT_HORIZONTAL_SCORE_RANGE
        )
        score = min(angle_score, horizontal_score)
        return (
            self._candidate(f"point_{side}", score, "static_rule", "arm_extended_side")
            if score > 0
            else None
        )

    def _squat(self, frame_data):
        scores = []
        p = frame_data["points"]
        for side in ("left", "right"):
            hip, knee, ankle = (
                p.get(f"{side}_hip"),
                p.get(f"{side}_knee"),
                p.get(f"{side}_ankle"),
            )
            if self._visible(hip, knee, ankle):
                knee_angle = angle_degrees(hip, knee, ankle)
                score = score_below(
                    knee_angle, SQUAT_KNEE_ANGLE_THRESHOLD, SQUAT_KNEE_ANGLE_SCORE_RANGE
                )
                if score > 0:
                    scores.append(score)
        return (
            self._candidate(
                "squat", sum(scores) / len(scores), "static_rule", "bent_knees"
            )
            if scores
            else None
        )

    def _detect_wave(self, frame_data):
        """Confirm one raised-hand out-and-back movement; never bridge missing points."""
        now = frame_data["timestamp"]
        result = None
        for side in ("left", "right"):
            p = frame_data["points"]
            wrist, shoulder = p.get(f"{side}_wrist"), p.get(f"{side}_shoulder")
            if not all(
                point
                and point.get("visibility", 0) >= WAVE_VISIBILITY_THRESHOLD
                and all(math.isfinite(point[k]) for k in ("x", "y"))
                for point in (wrist, shoulder)
            ):
                self.wave_states.pop(side, None)
                continue
            state = self.wave_states.get(side)
            # Freeze scale only for this short wave episode to avoid scale-induced motion.
            scale = state["scale"] if state else frame_data["scale"]
            x = (wrist["x"] - shoulder["x"]) / scale
            y = (wrist["y"] - shoulder["y"]) / scale
            if y > -WAVE_HAND_HEIGHT_THRESHOLD or not math.isfinite(now):
                self.wave_states.pop(side, None)
                continue
            if state and (
                not 0 < now - state["last_time"] <= WAVE_MAX_GAP_SECONDS
                or math.hypot(x - state["x"], y - state["y"]) > WAVE_MAX_STEP
            ):
                self.wave_states.pop(side, None)
                continue
            confidence = min(wrist["visibility"], shoulder["visibility"])
            if state is None:
                self.wave_states[side] = dict(
                    scale=scale,
                    start=now,
                    last_time=now,
                    x=x,
                    y=y,
                    anchor=x,
                    extreme=x,
                    direction=0,
                    armed=False,
                    fired=False,
                    confidence=confidence,
                )
                continue
            state.update(
                last_time=now, x=x, y=y, confidence=min(state["confidence"], confidence)
            )
            if state["fired"]:
                continue
            if not state["armed"]:
                state.update(anchor=x, extreme=x)
                if now - state["start"] >= WAVE_RAISE_SECONDS:
                    state.update(armed=True, start=now)
                continue
            elapsed = now - state["start"]
            if elapsed > WAVE_MAX_SECONDS:
                state.update(
                    start=now, anchor=x, extreme=x, direction=0, confidence=confidence
                )
                continue
            if state["direction"] == 0:
                delta = x - state["anchor"]
                if abs(delta) >= WAVE_AMPLITUDE_THRESHOLD:
                    state.update(direction=1 if delta > 0 else -1, extreme=x)
                continue
            direction = state["direction"]
            if direction * (x - state["extreme"]) > 0:
                state["extreme"] = x
            elif direction * (state["extreme"] - x) >= WAVE_AMPLITUDE_THRESHOLD:
                if elapsed >= WAVE_MIN_SECONDS:
                    state["fired"] = True
                    result = self._candidate(
                        "wave",
                        state["confidence"],
                        "temporal_rule",
                        f"{side}_raised_hand_out_and_back",
                    )
                else:
                    state.update(start=now, anchor=x, extreme=x, direction=0)
        return result

    def _fuse(self, candidates, frame_data):
        valid = [c for c in candidates if c["confidence"] >= FINAL_CONFIDENCE_THRESHOLD]
        if not valid:
            return self._unknown(
                "no_rule_matched", frame_data, frame_data["quality_score"]
            )
        labels = {candidate["label"] for candidate in valid}
        # 左右手同时满足侧向伸直时更像双手平举，不是单手指向指令，需要拒识
        if "point_left" in labels and "point_right" in labels:
            return self._unknown(
                "conflicting_point_directions", frame_data, frame_data["quality_score"]
            )
        # 挥手单帧常像举手，所以 wave 达标时优先于 raise_hand
        priority = {
            "squat": 0,
            "arms_cross": 1,
            "wave": 2,
            "raise_hand": 3,
            "point_left": 4,
            "point_right": 4,
        }
        valid.sort(
            key=lambda item: (priority.get(item["label"], 99), -item["confidence"])
        )
        return valid[0]

    def _body_center(self, points):
        lh, rh = points.get("left_hip"), points.get("right_hip")
        if self._visible(lh, rh):
            return (lh["sx"] + rh["sx"]) / 2.0, (lh["sy"] + rh["sy"]) / 2.0
        ls, rs = points.get("left_shoulder"), points.get("right_shoulder")
        if self._visible(ls, rs):
            return (ls["sx"] + rs["sx"]) / 2.0, (ls["sy"] + rs["sy"]) / 2.0
        return 0.0, 0.0

    def _body_scale(self, points, bbox):
        scales = []
        ls, rs, lh, rh = (
            points.get("left_shoulder"),
            points.get("right_shoulder"),
            points.get("left_hip"),
            points.get("right_hip"),
        )
        if self._visible(ls, rs, lh, rh):
            sc = ((ls["sx"] + rs["sx"]) / 2.0, (ls["sy"] + rs["sy"]) / 2.0)
            hc = ((lh["sx"] + rh["sx"]) / 2.0, (lh["sy"] + rh["sy"]) / 2.0)
            scales.append(math.hypot(sc[0] - hc[0], sc[1] - hc[1]))
        if self._visible(ls, rs):
            scales.append(math.hypot(ls["sx"] - rs["sx"], ls["sy"] - rs["sy"]) * 1.5)
        if self._visible(lh, rh):
            scales.append(math.hypot(lh["sx"] - rh["sx"], lh["sy"] - rh["sy"]) * 1.5)
        if bbox:
            scales.append(max(1.0, (bbox[3] - bbox[1]) * 0.15))
        # Prefer torso length, then shoulder width, hip width, and bbox height.
        return next(
            (scale for scale in scales if math.isfinite(scale) and scale > 0), 1.0
        )

    def _quality_score(self, points):
        names = [
            "left_shoulder",
            "right_shoulder",
            "left_elbow",
            "right_elbow",
            "left_wrist",
            "right_wrist",
            "left_hip",
            "right_hip",
        ]
        values = [points[name]["visibility"] for name in names if name in points]
        if not values:
            return 0.0
        visible_ratio = sum(v >= VISIBILITY_THRESHOLD for v in values) / len(names)
        return clamp(0.5 * visible_ratio + 0.5 * (sum(values) / len(values)))

    def _visible(self, *points):
        return all(
            point is not None and point.get("visibility", 0.0) >= VISIBILITY_THRESHOLD
            for point in points
        )

    def _candidate(self, label, confidence, source, reason):
        return {
            "label": label,
            "confidence": clamp(confidence),
            "source": source,
            "reason": reason,
        }

    def _unknown(self, reason, data, quality_score):
        return {
            "label": "unknown",
            "confidence": 1.0 - clamp(quality_score),
            "source": "unknown_rejector",
            "reason": reason,
            "raw_label": "unknown",
            "stable_label": "unknown",
            "quality_score": clamp(quality_score),
            "frame_index": data.get("frame_index", 0),
            "timestamp": data.get("timestamp", 0.0),
            "track_id": data.get("track_id", 0),
        }
