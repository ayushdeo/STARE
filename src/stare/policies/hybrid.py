"""
Hybrid: the first ceil(f x budget) regions come from a non-adaptive base design and the rest from a feedback
policy. The first phase equals the prefix of the base design's own selection.
"""
from __future__ import annotations
import math
from .base import Policy
from ..simulator import AcquisitionState


class HybridPolicy(Policy):
    closed_loop = True

    def __init__(self, coverage: Policy, feedback: Policy, frac: float):
        if not 0.0 < frac < 1.0:
            raise ValueError("frac must be in (0, 1)")
        self.coverage, self.feedback, self.frac = coverage, feedback, frac

    def select(self, state: AcquisitionState):
        n_cov = math.ceil(self.frac * state.budget)
        if len(state.profiled) < n_cov:
            return self.coverage.select(state)
        return self.feedback.select(state)
