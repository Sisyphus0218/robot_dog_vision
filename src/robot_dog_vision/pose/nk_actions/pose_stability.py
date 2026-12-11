"""静态动作持续确认与短暂丢点容错。"""

from .recognition_utils import (
    STATIC_ACTION_HOLD_SECONDS,
    STATIC_ACTION_LABELS,
    STATIC_ACTION_MAX_GAP_SECONDS,
)


class StaticHoldMixin:
    """为 PoseRecognizer 提供静态动作保持逻辑。"""

    def _apply_static_hold(self, raw_result):
        raw_label = raw_result["label"]
        raw_reason = raw_result.get("reason", "")
        raw_result["raw_label"] = raw_label
        raw_result["stable_label"] = raw_label
        raw_result["raw_reason"] = raw_reason

        if raw_label == "wave":
            self._reset_pending_static()
            raw_result["reason"] = "wave_immediate"
            return raw_result

        if not self.enable_static_hold:
            self._reset_pending_static()
            return raw_result

        timestamp = raw_result.get("timestamp", 0.0)
        if raw_label not in STATIC_ACTION_LABELS:
            return self._handle_static_gap(raw_result, timestamp)

        gap_seconds = max(0.0, timestamp - self.pending_static_last_seen)
        if (
            self.pending_static_label != raw_label
            or timestamp < self.pending_static_start
            or gap_seconds > STATIC_ACTION_MAX_GAP_SECONDS
        ):
            self.pending_static_label = raw_label
            self.pending_static_start = timestamp
            self.pending_static_confirmed = False

        self.pending_static_last_seen = timestamp
        self.pending_static_confidence = raw_result.get("confidence", 0.0)
        hold_seconds = max(0.0, timestamp - self.pending_static_start)
        if hold_seconds >= STATIC_ACTION_HOLD_SECONDS:
            self.pending_static_confirmed = True
            raw_result["reason"] = "stable_static_action"
            raw_result["hold_seconds"] = hold_seconds
            return raw_result

        pending = self._unknown(
            "pending_static_action", raw_result, raw_result.get("quality_score", 0.0)
        )
        pending.update(
            {
                "raw_label": raw_label,
                "stable_label": "unknown",
                "raw_confidence": raw_result.get("confidence", 0.0),
                "raw_reason": raw_reason,
                "pending_seconds": hold_seconds,
                "required_hold_seconds": STATIC_ACTION_HOLD_SECONDS,
            }
        )
        return pending

    def _handle_static_gap(self, raw_result, timestamp):
        if (
            self.pending_static_label is None
            or timestamp < self.pending_static_last_seen
        ):
            self._reset_pending_static()
            return raw_result
        gap_seconds = timestamp - self.pending_static_last_seen
        if gap_seconds > STATIC_ACTION_MAX_GAP_SECONDS:
            self._reset_pending_static()
            return raw_result

        raw_result.update(
            {
                "pending_static_label": self.pending_static_label,
                "gap_seconds": gap_seconds,
                "max_gap_seconds": STATIC_ACTION_MAX_GAP_SECONDS,
            }
        )
        if not self.pending_static_confirmed:
            raw_result["reason"] = "pending_static_gap_tolerance"
            return raw_result

        raw_result.update(
            {
                "label": self.pending_static_label,
                "stable_label": self.pending_static_label,
                "confidence": self.pending_static_confidence,
                "source": "static_hold",
                "reason": "stable_static_gap_tolerance",
            }
        )
        return raw_result

    def _reset_pending_static(self):
        self.pending_static_label = None
        self.pending_static_start = 0.0
        self.pending_static_last_seen = 0.0
        self.pending_static_confidence = 0.0
        self.pending_static_confirmed = False
