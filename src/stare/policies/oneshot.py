"""
One-shot ranker after SpatialFinder: scores regions once from image embeddings by rare-cluster membership
and distance to the cluster centroid, a simplification of SpatialFinder's diversity score without its cell
classifier or pathologist labelling.
"""
from __future__ import annotations
import numpy as np
from .base import Policy
from ..simulator import AcquisitionState


class OneShotPolicy(Policy):
    closed_loop = False

    def __init__(self, n_clusters: int = 8, seed: int = 0):
        self.n_clusters = n_clusters
        self.seed = seed
        self._order: list[int] | None = None

    def _score_all_regions(self, state: AcquisitionState) -> np.ndarray:
        """(R,) diversity score from image embeddings ONLY (no measured expression)."""
        from sklearn.cluster import KMeans
        emb = state.slide.image_embeddings
        R = emb.shape[0]
        k = int(min(self.n_clusters, max(1, R)))
        km = KMeans(n_clusters=k, random_state=self.seed, n_init=10).fit(emb)
        labels = km.labels_
        centers = km.cluster_centers_
        counts = np.bincount(labels, minlength=k).astype(float)

        rare = 1.0 / counts[labels]
        dist = np.linalg.norm(emb - centers[labels], axis=1)

        def z(x):
            s = x.std()
            return (x - x.mean()) / s if s > 1e-12 else np.zeros_like(x)

        return z(rare) + z(dist)

    def select(self, state: AcquisitionState):
        if self._order is None:
            scores = self._score_all_regions(state)
            self._order = list(np.argsort(-scores))
        for i in self._order:
            if not state.mask[i]:
                return int(i)
        raise RuntimeError("no unprofiled region left")
