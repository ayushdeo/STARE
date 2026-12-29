"""
Stage 5: the gene-free local-variance policy selects the same regions as the original, and the location-aware imputer
reads only profiled values and recovers spatial structure that the image does not show.
"""
import numpy as np
import pytest

from stare.imputer import build_imputer
from stare.metrics import per_gene_pcc
from stare.policies import FeedbackAblation, HybridPolicy, LocalVarianceGramPolicy, LocalVariancePolicy, build_policy
from stare.simulator import AcquisitionSimulator, Slide


def make_slide(seed, side=22, genes=80):
    rng = np.random.default_rng(seed)
    gx, gy = np.meshgrid(np.arange(side), np.arange(side))
    co = np.stack([gx.ravel(), gy.ravel()], 1) * 100.0
    d2 = ((co[:, None] - co[None]) ** 2).sum(2) / 100.0 ** 2
    X = np.exp(-d2 / 8.0) @ rng.normal(size=(len(co), genes))
    X = X / X.std(0) + 0.2 * rng.normal(size=X.shape)
    X = np.log1p(np.clip(X, 0, None)).astype(np.float32)
    return Slide("synthetic", co, rng.normal(size=(len(co), 1536)).astype(np.float32), X, np.argsort(-X.var(0))[:50])


def picks(slide, policy, budget=0.2):
    sim = AcquisitionSimulator(slide, None, budget)
    st = sim.reset()
    while not sim.done:
        st = sim.reveal(policy.select(st))
    return sim.profiled


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("wrap", ["alone", "permuted", "after_grid"])
def test_gram_policy_matches_original(seed, wrap):
    f = {"alone": lambda p: p, "permuted": lambda p: FeedbackAblation(p, "permute", seed=1),
         "after_grid": lambda p: HybridPolicy(build_policy("grid"), p, 0.5)}[wrap]
    sl = make_slide(seed)
    assert picks(sl, f(LocalVariancePolicy())) == picks(sl, f(LocalVarianceGramPolicy()))


def test_spatial_gp_reads_only_profiled_values_and_uses_location():
    sl = make_slide(0); rng = np.random.default_rng(1)
    prof = rng.choice(sl.n_regions, 80, replace=False); hold = np.setdiff1d(np.arange(sl.n_regions), prof)
    gp = build_imputer("spatial_gp"); pred = gp.predict(sl, prof, hold)
    X = sl.expression.copy(); X[hold] = 99.0
    other = Slide("synthetic", sl.region_coords, sl.image_embeddings, X, sl.hvg_idx)
    assert np.array_equal(pred, gp.predict(other, prof, hold))
    some = Slide("synthetic", sl.region_coords, sl.image_embeddings, sl.expression[:, :5], np.arange(5))
    assert np.allclose(pred[:, :5], gp.predict(some, prof, hold), atol=1e-8)
    assert np.nanmean(per_gene_pcc(sl.expression[hold], pred)) > 0.5
    assert np.isfinite(gp.predict(sl, prof[:2], hold)).all()
