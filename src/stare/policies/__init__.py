"""
Acquisition policies and their registry. select(state) returns the next region to profile.

Non-adaptive: random, grid, kmeans, oneshot, var_greedy, mi_greedy. Sequential fixed designs: error_reduction
(and its maximum-uncertainty variant). Feedback policies: residual, local_variance. Competitor objectives:
diversity, roi_seeking. Wrappers: FeedbackAblation, HybridPolicy.
"""
from .base import Policy
from .naive import RandomPolicy, GridPolicy, VariancePolicy, KMeansImagePolicy
from .oneshot import OneShotPolicy
from .error_reduction import ErrorReductionPolicy
from .placement import VarianceGreedyPolicy, MIGreedyPolicy
from .local_variance import LocalVariancePolicy, LocalVarianceGramPolicy
from .competitors import DiversityPolicy, ROISeekingPolicy
from .residual import ResidualPolicy
from .feedback import FeedbackAblation
from .hybrid import HybridPolicy

REGISTRY = {
    "random": RandomPolicy,
    "grid": GridPolicy,
    "variance": VariancePolicy,
    "kmeans": KMeansImagePolicy,
    "oneshot": OneShotPolicy,
    "var_greedy": VarianceGreedyPolicy,
    "mi_greedy": MIGreedyPolicy,
    "error_reduction": ErrorReductionPolicy,
    "local_variance": LocalVariancePolicy,
    "diversity": DiversityPolicy,
    "roi_seeking": ROISeekingPolicy,
    "residual": ResidualPolicy,
}


def build_policy(name: str, **kw) -> Policy:
    if name not in REGISTRY:
        raise ValueError(f"unknown policy '{name}'; options: {list(REGISTRY)}")
    return REGISTRY[name](**kw)
