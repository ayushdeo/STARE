"""
Policy interface. closed_loop marks policies whose selection reads measured expression.
"""
from __future__ import annotations
import numpy as np
from ..simulator import AcquisitionState


class Policy:
    closed_loop: bool = False

    def select(self, state: AcquisitionState) -> int | list[int]:
        """Return the next region index (or list, for round_size>1) to profile,
        chosen from state.unprofiled."""
        raise NotImplementedError
