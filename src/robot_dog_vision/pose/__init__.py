__all__ = [
    "Keypoint2D",
    "PoseEstimator",
]


def __getattr__(name):
    if name in __all__:
        from .pose_estimator import Keypoint2D, PoseEstimator
        return {"Keypoint2D": Keypoint2D, "PoseEstimator": PoseEstimator}[name]
    raise AttributeError(name)
