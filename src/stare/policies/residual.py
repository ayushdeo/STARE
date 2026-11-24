"""
Residual policy: the error-reduction form with the uncertainty replaced by an estimate of the imputer's error,
the leave-one-out residual of the image ridge model averaged over each candidate's 10 nearest profiled regions,
times one minus the graph influence.
"""
from __future__ import annotations
import numpy as np
from .error_reduction import ErrorReductionPolicy
from .. import config


class ResidualPolicy(ErrorReductionPolicy):
    closed_loop = True

    def __init__(self, imputer, n_genes: int = 256, k_prof: int = 10, er_k: int = config.GREEDY_ER_K):
        super().__init__(imputer, criterion="error_reduction", er_k=er_k)
        if not hasattr(imputer, "_rff") or not hasattr(imputer, "_influence_uncertainty"):
            raise ValueError("ResidualPolicy requires the graphflow imputer")
        self.n_genes, self.k_prof = n_genes, k_prof

    def _loo_residuals(self, state) -> np.ndarray:
        prof = np.asarray(state.profiled, dtype=int)
        Y = state.slide.expression[prof].astype(np.float64)
        sd = Y.std(0)
        g = np.argsort(-sd)[: min(self.n_genes, Y.shape[1])]
        Yg = (Y[:, g] - Y[:, g].mean(0)) / np.clip(sd[g], 1e-8, None)
        P = self.imputer._rff(state.slide)[prof]
        Minv = np.linalg.inv(P.T @ P + self.imputer.ridge_alpha * np.eye(P.shape[1]))
        PM = P @ Minv
        h = np.einsum("ij,ij->i", PM, P)
        resid = Yg - PM @ (P.T @ Yg)
        loo = resid / np.clip(1.0 - h, 1e-6, None)[:, None]
        return (loo ** 2).mean(1)

    def _unit_error(self, state):
        unpro, prof = state.unprofiled, np.asarray(state.profiled, dtype=int)
        infl_unc = self.imputer._influence_uncertainty(state)
        if prof.size < 2:
            return infl_unc
        r = self._loo_residuals(state)
        from sklearn.neighbors import NearestNeighbors
        F = self.imputer.features(state.slide)
        k = int(min(self.k_prof, prof.size))
        _, nn = NearestNeighbors(n_neighbors=k).fit(F[prof]).kneighbors(F[unpro])
        return r[nn].mean(1) * infl_unc
