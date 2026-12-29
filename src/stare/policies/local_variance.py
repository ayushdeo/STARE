"""
Local-variance policy: scores a candidate by the kernel-weighted variance of measured expression around it
plus beta times its distance to the nearest profiled region (beta = 0.5).
"""
from __future__ import annotations
import numpy as np
from .base import Policy
from ..simulator import AcquisitionState
from .. import config


def _zscore(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    s = x.std()
    return np.zeros_like(x) if s < 1e-12 else (x - x.mean()) / s


class LocalVariancePolicy(Policy):
    """Adaptive policy whose selection score depends explicitly on measured expression values."""
    closed_loop = True

    def __init__(self, beta: float = 0.5, lengthscale_frac: float = 0.1, seed: int = 0):
        self.beta = beta
        self.lengthscale_frac = lengthscale_frac
        self.rng = np.random.default_rng(seed)
        self._acc = None

    def _accumulate(self, state):
        """Running kernel sums over the profiled set, updated by one rank-1 term per newly revealed
        region (the profiled list only grows within an episode):
            S0_i = sum_j K_ij,  S1_i = sum_j K_ij y_j,  S2_i = sum_j K_ij y_j^2,  mind2_i = min_j d_ij^2.
        Same quantities as recomputing K (U x t) @ y (t x G) every step, at O(R G) per step instead of
        O(R t G) -- the difference between minutes and days on 6-9k-spot Visium slides."""
        prof = [int(i) for i in state.profiled]
        acc = self._acc
        if acc is None or acc["slide"] is not state.slide or prof[:len(acc["done"])] != acc["done"]:
            co = state.slide.region_coords.astype(np.float64)
            R, G = state.slide.expression.shape
            acc = self._acc = {"slide": state.slide, "done": [], "co": co,
                               "ell": max(float(np.linalg.norm(co.max(0) - co.min(0))) * self.lengthscale_frac, 1e-6),
                               "S0": np.zeros(R), "S1": np.zeros((R, G)), "S2": np.zeros((R, G)),
                               "mind2": np.full(R, np.inf)}
        co, ell = acc["co"], acc["ell"]
        for j in prof[len(acc["done"]):]:
            d2 = ((co - co[j]) ** 2).sum(1)
            k = np.exp(-d2 / (2.0 * ell ** 2))
            y = state.slide.expression[j].astype(np.float64)
            acc["S0"] += k
            acc["S1"] += k[:, None] * y[None, :]
            acc["S2"] += k[:, None] * (y ** 2)[None, :]
            np.minimum(acc["mind2"], d2, out=acc["mind2"])
            acc["done"].append(j)
        return acc

    def _cold_start(self, state, unpro):
        co = state.slide.region_coords
        centroid = co.mean(0)
        d = np.linalg.norm(co[unpro] - centroid, axis=1)
        return int(unpro[np.argmin(d)])

    def select(self, state: AcquisitionState):
        unpro = state.unprofiled
        if unpro.size == 0:
            raise RuntimeError("no unprofiled region left")
        if state.profiled.size == 0:
            return self._cold_start(state, unpro)

        acc = self._accumulate(state)
        S0 = np.clip(acc["S0"][unpro], 1e-12, None)[:, None]
        Ey = acc["S1"][unpro] / S0
        Ey2 = acc["S2"][unpro] / S0
        exploit = np.clip(Ey2 - Ey ** 2, 0.0, None).mean(1)
        explore = np.sqrt(acc["mind2"][unpro])

        score = _zscore(exploit) + self.beta * _zscore(explore)
        return int(unpro[int(np.argmax(score))])


class LocalVarianceGramPolicy(LocalVariancePolicy):
    """The same policy with the gene dimension removed from the per-step cost. The mean over genes of the
    kernel-weighted variance needs only inner products between measured profiles,
        mean_g Var_i = T_i / S0_i - Q_i / S0_i^2,  T_i = sum_j K_ij |y_j|^2 / G,  Q_i = sum_jj' K_ij K_ij' y_j.y_j' / G,
    so a step costs O(R t) instead of O(R G). Selections match LocalVariancePolicy (tests/test_stage5.py)."""

    def _accumulate(self, state):
        prof = [int(i) for i in state.profiled]
        acc = self._acc
        if acc is None or acc["slide"] is not state.slide or prof[:len(acc["done"])] != acc["done"]:
            co = state.slide.region_coords.astype(np.float64)
            R = co.shape[0]
            acc = self._acc = {"slide": state.slide, "done": [], "co": co,
                               "ell": max(float(np.linalg.norm(co.max(0) - co.min(0))) * self.lengthscale_frac, 1e-6),
                               "S0": np.zeros(R), "T": np.zeros(R), "Q": np.zeros(R), "mind2": np.full(R, np.inf),
                               "K": np.zeros((R, 64), order="F")}
        for j in prof[len(acc["done"]):]:
            X, t = state.slide.expression, len(acc["done"])
            d2 = ((acc["co"] - acc["co"][j]) ** 2).sum(1)
            k = np.exp(-d2 / (2.0 * acc["ell"] ** 2))
            y = X[j].astype(np.float64)
            yy = float(y @ y) / y.size
            if t:
                gram = X[acc["done"]].astype(np.float64) @ y / y.size
                acc["Q"] += 2.0 * k * (acc["K"][:, :t] @ gram)
            acc["Q"] += k * k * yy
            acc["T"] += k * yy
            acc["S0"] += k
            np.minimum(acc["mind2"], d2, out=acc["mind2"])
            if t >= acc["K"].shape[1]:
                acc["K"] = np.concatenate([acc["K"], np.zeros_like(acc["K"])], axis=1, dtype=np.float64)
                acc["K"] = np.asfortranarray(acc["K"])
            acc["K"][:, t] = k
            acc["done"].append(j)
        return acc

    def select(self, state: AcquisitionState):
        unpro = state.unprofiled
        if unpro.size == 0:
            raise RuntimeError("no unprofiled region left")
        if state.profiled.size == 0:
            return self._cold_start(state, unpro)
        acc = self._accumulate(state)
        S0 = np.clip(acc["S0"][unpro], 1e-12, None)
        exploit = np.clip(acc["T"][unpro] / S0 - acc["Q"][unpro] / S0 ** 2, 0.0, None)
        score = _zscore(exploit) + self.beta * _zscore(np.sqrt(acc["mind2"][unpro]))
        return int(unpro[int(np.argmax(score))])
