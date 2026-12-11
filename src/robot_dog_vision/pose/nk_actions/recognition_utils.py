import math

VISIBILITY_THRESHOLD = 0.45
MIN_QUALITY_SCORE = 0.35
SMOOTHING_ALPHA = 0.55

RAISE_HAND_MARGIN_THRESHOLD = 0.25
RAISE_HAND_MARGIN_SCORE_RANGE = 0.45
POINT_HORIZONTAL_THRESHOLD = 0.45
POINT_HORIZONTAL_SCORE_RANGE = 0.45
POINT_ARM_ANGLE_THRESHOLD = 135.0
POINT_ARM_ANGLE_SCORE_RANGE = 35.0
ARMS_CROSS_DISTANCE_THRESHOLD = 0.85
ARMS_CROSS_DISTANCE_SCORE_RANGE = 0.85
SQUAT_KNEE_ANGLE_THRESHOLD = 135.0
SQUAT_KNEE_ANGLE_SCORE_RANGE = 55.0

# Wave uses one uninterrupted raised-hand episode, not a mixed-action window.
WAVE_VISIBILITY_THRESHOLD = 0.60
WAVE_HAND_HEIGHT_THRESHOLD = 0.15
WAVE_RAISE_SECONDS = 0.15
WAVE_AMPLITUDE_THRESHOLD = 0.35
WAVE_MIN_SECONDS = 0.40
WAVE_MAX_SECONDS = 2.50
WAVE_MAX_GAP_SECONDS = 0.12
WAVE_MAX_STEP = 0.35
FINAL_CONFIDENCE_THRESHOLD = 0.55

STATIC_ACTION_HOLD_SECONDS = 0.3
STATIC_ACTION_MAX_GAP_SECONDS = 0.12
STATIC_ACTION_LABELS = {
    "raise_hand",
    "arms_cross",
    "squat",
    "point_left",
    "point_right",
}


def clamp(value, low=0.0, high=1.0):
    # 将数值限制在指定范围内
    return max(low, min(high, value))


def score_above(value, threshold, score_range):
    # 计算超过判断阈值后的线性分数
    if score_range <= 0:
        return 0.0
    return clamp((value - threshold) / score_range)


def score_below(value, threshold, score_range):
    # 计算低于判断阈值后的线性分数
    if score_range <= 0:
        return 0.0
    return clamp((threshold - value) / score_range)


def distance(point_a, point_b):
    # 计算两个归一化关键点的欧氏距离
    return math.hypot(point_a["nx"] - point_b["nx"], point_a["ny"] - point_b["ny"])


def angle_degrees(point_a, point_b, point_c):
    # 计算 a-b-c 在 b 点的夹角
    ba_x = point_a["nx"] - point_b["nx"]
    ba_y = point_a["ny"] - point_b["ny"]
    bc_x = point_c["nx"] - point_b["nx"]
    bc_y = point_c["ny"] - point_b["ny"]
    norm_ba = math.hypot(ba_x, ba_y)
    norm_bc = math.hypot(bc_x, bc_y)
    if norm_ba == 0 or norm_bc == 0:
        return 0.0
    cosine = clamp((ba_x * bc_x + ba_y * bc_y) / (norm_ba * norm_bc), -1.0, 1.0)
    return math.degrees(math.acos(cosine))
