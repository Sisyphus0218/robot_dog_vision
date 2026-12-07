from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torchreid.reid.utils import FeatureExtractor as TorchReIDFeatureExtractor


class FeatureExtractor:
    """Extract normalized OSNet features from BGR images."""

    def __init__(
        self,
        model_path: str | Path,
        feature_dim: int = 512,
        device: str = "cuda",
    ) -> None:
        self.model_path = Path(model_path)
        self.feature_dim = feature_dim
        self.device = device
        self._extractor: TorchReIDFeatureExtractor | None = None

    def _get_extractor(self) -> TorchReIDFeatureExtractor:
        if self._extractor is None:
            if not self.model_path.is_file():
                raise FileNotFoundError(f"OSNet weights not found: {self.model_path}")

            model_name = self.model_path.stem.split("_msmt17_", 1)[0]
            self._extractor = TorchReIDFeatureExtractor(
                model_name=model_name,
                model_path=str(self.model_path),
                device=self.device,
                verbose=False,
            )

        return self._extractor

    def extract_features(
        self,
        bgr_images: np.ndarray | list[np.ndarray],
    ) -> torch.Tensor:
        """Return L2-normalized features with shape (N, feature_dim)."""
        if isinstance(bgr_images, np.ndarray):
            bgr_images = [bgr_images]
        if not bgr_images:
            raise ValueError("No images provided for feature extraction.")

        rgb_images = [cv2.cvtColor(image, cv2.COLOR_BGR2RGB) for image in bgr_images]
        features = self._get_extractor()(rgb_images)

        if features.ndim != 2 or features.shape[1] != self.feature_dim:
            raise RuntimeError(
                f"Expected features with shape (N, {self.feature_dim}), "
                f"got {tuple(features.shape)}"
            )

        return F.normalize(features, p=2, dim=1)
