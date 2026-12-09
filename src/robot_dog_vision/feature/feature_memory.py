from collections import deque

import torch


class FeatureMemory:
    def __init__(
        self,
        feature_dim: int,
        short_term_capacity: int,
        long_term_capacity: int,
        device: str = "cuda",
    ):
        self.feature_dim = feature_dim
        self.device = torch.device(device)

        self.short_term_memory: deque[torch.Tensor] = deque(maxlen=short_term_capacity)
        self.long_term_memory: deque[torch.Tensor] = deque(maxlen=long_term_capacity)

    @property
    def short_term_count(self) -> int:
        return len(self.short_term_memory)

    @property
    def long_term_count(self) -> int:
        return len(self.long_term_memory)

    @property
    def count(self) -> int:
        return len(self.short_term_memory) + len(self.long_term_memory)

    def add_short_term_memory(self, features: torch.Tensor | None) -> None:
        if features is None:
            return
        for feature in features:
            self.short_term_memory.append(
                feature.detach().to(device=self.device, copy=True)
            )

    def add_long_term_memory(self, features: torch.Tensor | None) -> None:
        if features is None:
            return
        for feature in features:
            self.long_term_memory.append(
                feature.detach().to(device=self.device, copy=True)
            )

    def clear_short_term_memory(self) -> None:
        self.short_term_memory.clear()

    def clear_long_term_memory(self) -> None:
        self.long_term_memory.clear()

    def clear(self) -> None:
        self.short_term_memory.clear()
        self.long_term_memory.clear()

    def all_features(self) -> torch.Tensor:
        features = [
            *self.long_term_memory,
            *self.short_term_memory,
        ]

        if not features:
            return torch.empty(
                (0, self.feature_dim),
                dtype=torch.float32,
                device=self.device,
            )

        return torch.stack(
            features,
            dim=0,
        ).to(device=self.device)

    def calculate_similarity_scores(
        self,
        query_features: torch.Tensor,
        top_k: int = 3,
    ) -> torch.Tensor:
        """Calculate each query's similarity score against the target features."""
        if top_k <= 0:
            raise ValueError("top_k must be positive")

        target_features = self.all_features()
        if target_features.size(0) == 0:
            raise ValueError("Target feature memory is empty")

        # [num_queries, feature_dim] @ [num_gallery, feature_dim].T
        # -> [num_queries, num_gallery]
        #            target_feature1  target_feature2 ...
        # query1     similarity1_1    similarity1_2
        # query2     similarity2_1    similarity2_2
        # ...
        query_features = query_features.to(
            device=target_features.device,
            dtype=target_features.dtype,
        )
        similarity_matrix = query_features @ target_features.T

        # Average each query's top-k similarity scores.
        num_neighbors = min(top_k, target_features.shape[0])
        similarity_scores = similarity_matrix.topk(
            k=num_neighbors,
            dim=1,
        ).values.mean(dim=1)

        return similarity_scores.detach()
