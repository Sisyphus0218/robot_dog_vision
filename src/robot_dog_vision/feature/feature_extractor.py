from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from boxmot.reid import ReIDConfig, create_reid_encoder
from boxmot.structures import Boxes, Detections, Frame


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

        self.encoder = create_reid_encoder(
            ReIDConfig(
                model=self.model_path,
                device=self.device,
                precision="fp16" if self.device != "cpu" else "fp32",
                allow_download=False,
            )
        )

    def extract_features(
        self,
        bgr_images: np.ndarray | list[np.ndarray],
    ) -> torch.Tensor:
        """Return L2-normalized features with shape (N, feature_dim)."""
        if isinstance(bgr_images, np.ndarray):
            bgr_images = [bgr_images]
        if not bgr_images:
            raise ValueError("No images provided for feature extraction.")

        frames: list[Frame] = []
        detections: list[Detections] = []

        for idx, bgr in enumerate(bgr_images):
            h, w = bgr.shape[:2]
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            tensor = torch.from_numpy(rgb).permute(2, 0, 1).contiguous()
            sample_id = f"crop_{idx}"

            frames.append(Frame(image=tensor, sample_id=sample_id))
            detections.append(
                Detections(
                    geometry=Boxes(
                        torch.tensor(
                            [[0.0, 0.0, float(w), float(h)]], dtype=torch.float32
                        )
                    ),
                    scores=torch.ones(1, dtype=torch.float32),
                    class_ids=torch.zeros(1, dtype=torch.int64),
                    sample_id=sample_id,
                )
            )

        embeddings = self.encoder.encode(frames, detections)
        features = torch.cat(embeddings, dim=0).to(device=self.device)

        if features.ndim != 2 or features.shape[1] != self.feature_dim:
            raise RuntimeError(
                f"Expected features with shape (N, {self.feature_dim}), "
                f"got {tuple(features.shape)}"
            )

        return F.normalize(features, p=2, dim=1)
