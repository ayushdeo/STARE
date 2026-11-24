"""
Feedback ablations: run a policy unchanged while it sees permuted values (another region's expression) or
constant values (the slide mean). The imputer and the scores always use the true values.
"""
from __future__ import annotations
import numpy as np
from dataclasses import replace
from .base import Policy
from ..simulator import AcquisitionState
from .. import config


class FeedbackAblation(Policy):
    closed_loop = False

    def __init__(self, inner: Policy, mode: str = "permute", seed: int = config.SEED):
        if mode not in ("permute", "constant"):
            raise ValueError(mode)
        self.inner, self.mode, self.seed = inner, mode, seed
        self._shadow = None

    def _shadow_slide(self, slide):
        if self._shadow is not None and self._shadow[0] is slide:
            return self._shadow[1]
        X = slide.expression
        if self.mode == "permute":
            perm = np.random.default_rng(self.seed).permutation(X.shape[0])
            Xs = X[perm]
        else:
            Xs = np.broadcast_to(X.mean(0, keepdims=True), X.shape).copy()
        sh = replace(slide, expression=Xs)
        self._shadow = (slide, sh)
        return sh

    def select(self, state: AcquisitionState):
        sh = self._shadow_slide(state.slide)
        return self.inner.select(AcquisitionState(slide=sh, profiled=state.profiled, mask=state.mask,
                                                  budget=state.budget))
