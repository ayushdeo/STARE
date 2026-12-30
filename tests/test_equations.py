"""
Every equation printed in the paper, written out directly from its definition (loops, no shared code), must give the
same numbers as the package that produced the results. Equation names follow the paper.
"""
import itertools, math, os, sys
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from stare import config, metrics, stats
from stare.imputer import build_imputer
from stare.policies import FeedbackAblation, HybridPolicy, build_policy
from stare.policies.placement import _GreedyEngine, _joint_features
from stare.simulator import AcquisitionSimulator, AcquisitionState, Slide


@pytest.fixture(scope="module")
def slide():
    rng = np.random.default_rng(3)
    N, G = 160, 70
    lat = rng.normal(size=(N, 80))
    emb = lat @ rng.normal(size=(80, 200)); emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    y = np.maximum(lat[:, :8] @ rng.normal(size=(8, G)) + rng.normal(scale=.4, size=(N, G)), 0)
    return Slide("t", rng.uniform(0, 3000, (N, 2)), emb.astype(np.float32), y.astype(np.float32), np.argsort(-y.var(0))[:50])


@pytest.fixture(scope="module")
def P():
    return np.random.default_rng(4).choice(160, 24, replace=False)


def state(slide, P):
    m = np.zeros(slide.n_regions, bool); m[P] = True
    return AcquisitionState(slide, np.asarray(P), m, 40)


def z(x):
    return (x - x.mean()) / x.std()


def image_components(slide):
    X = slide.image_embeddings.astype(float); X = X - X.mean(0)
    U, S, _ = np.linalg.svd(X, full_matrices=False)
    Z = U[:, :64] * S[:64]
    return Z / Z.std(0)


def unit_box(slide):
    c = slide.region_coords
    return (c - c.min(0)) / (c.max(0) - c.min(0))


def graph_matrix(slide):
    """A: i and j are linked if either is among the other's 8 nearest regions; rows sum to one."""
    F = np.hstack([image_components(slide), unit_box(slide)]); N = len(F)
    D = np.array([[np.linalg.norm(F[i] - F[j]) if i != j else np.inf for j in range(N)] for i in range(N)])
    L = np.zeros((N, N))
    for i in range(N):
        for j in np.argsort(D[i])[:8]:
            L[i, j] = L[j, i] = 1
    return F, D, L / L.sum(1, keepdims=True)


def uncertainty(A, P):
    c = np.zeros(len(A)); c[P] = 1
    for _ in range(20):
        c = 0.5 * c + 0.5 * A @ c; c[P] = 1
    return 1 - c


def test_random_features_converge_to_the_gaussian_kernel(slide):
    """512 random features approximate exp(-|z_i - z_j|^2 / 2m^2), m the median distance; more features remove the error."""
    from stare.imputer import GraphFlowImputer
    Z = image_components(slide); pairs = list(itertools.combinations(range(160), 2))
    d = np.array([np.linalg.norm(Z[i] - Z[j]) for i, j in pairs]); k = np.exp(-d ** 2 / (2 * np.median(d) ** 2))
    I, J = np.array(pairs).T
    rms = {}
    for D in (512, 25600):
        phi = GraphFlowImputer(rff_dim=D)._rff(slide)
        rms[D] = np.sqrt(np.mean(((phi[I] * phi[J]).sum(1) - k) ** 2))
    assert rms[512] < 0.06 and rms[25600] < 0.0085


def test_graph_imputer(slide, P):
    imp = build_imputer("graphflow"); st = state(slide, P); _, _, A = graph_matrix(slide)
    phi, Y = imp._rff(slide), slide.expression.astype(float)
    B = np.linalg.inv(phi[P].T @ phi[P] + 10 * np.eye(512)) @ phi[P].T @ Y[P]
    yhat = phi @ B; yhat[P] = Y[P]
    for _ in range(20):
        yhat = 0.5 * yhat + 0.5 * A @ yhat; yhat[P] = Y[P]
    assert np.allclose(imp.impute(st), yhat[st.unprofiled], atol=1e-7)
    assert np.allclose(imp.uncertainty(st), uncertainty(A, P)[st.unprofiled], atol=1e-10)


def error_reduction_score(D, U, per_region):
    """Sum of per_region over the 15 nearest unmeasured regions of i in the feature space, i included."""
    D = D.copy(); np.fill_diagonal(D, 0)
    return np.array([sum(per_region[j] for j in sorted(U, key=lambda j: D[i, j])[:15]) for i in U])


def test_error_reduction_and_residual_policies(slide, P):
    imp = build_imputer("graphflow"); st = state(slide, P); U = st.unprofiled
    F, D, A = graph_matrix(slide); u = uncertainty(A, P)
    er = build_policy("error_reduction", imputer=imp)
    s = error_reduction_score(D, U, u)
    assert np.allclose(er._error_reduction_scores(st, U), s) and er.select(st) == U[np.argmax(s)]

    mu = build_policy("error_reduction", imputer=imp, criterion="uncertainty", use_image=False, use_spatial=False)
    assert mu.select(st) == U[np.argmax(u[U])]

    Y = slide.expression[P].astype(float)
    genes = np.argsort(-Y.std(0))[:256]; Yt = z_cols(Y[:, genes])
    phi = imp._rff(slide)[P]; M = np.linalg.inv(phi.T @ phi + 10 * np.eye(512))
    r = np.zeros(len(P))
    for j in range(len(P)):                                      # squared leave-one-out error, averaged over genes
        h = phi[j] @ M @ phi[j]
        r[j] = np.mean([((Yt[j, g] - phi[j] @ M @ phi.T @ Yt[:, g]) / (1 - h)) ** 2 for g in range(len(genes))])
    # the shortcut above equals actually leaving region j out of the ridge fit
    j = 5; k = np.arange(len(P)) != j
    W = np.linalg.solve(phi[k].T @ phi[k] + 10 * np.eye(512), phi[k].T @ Yt[k])
    assert np.isclose(np.mean((Yt[j] - phi[j] @ W) ** 2), r[j])
    e = np.zeros(slide.n_regions)
    for i in U:
        near = sorted(range(len(P)), key=lambda q: np.linalg.norm(F[i] - F[P[q]]))[:10]
        e[i] = u[i] * np.mean(r[near])
    pol = build_policy("residual", imputer=imp); s = error_reduction_score(D, U, e)
    assert np.allclose(pol._error_reduction_scores(st, U), s) and pol.select(st) == U[np.argmax(s)]


def z_cols(Y):
    return (Y - Y.mean(0)) / np.clip(Y.std(0), 1e-8, None)


def local_variance_score(slide, P, U, beta, width):
    c, Y = slide.region_coords, slide.expression.astype(float)
    ell = width * np.linalg.norm(c.max(0) - c.min(0)); v, d = [], []
    for i in U:
        k = np.array([np.exp(-np.sum((c[i] - c[j]) ** 2) / (2 * ell ** 2)) for j in P]); w = k / k.sum()
        m = w @ Y[P]
        v.append(np.mean(w @ (Y[P] - m) ** 2))
        d.append(min(np.linalg.norm(c[i] - c[j]) for j in P))
    return z(np.array(v)) + beta * z(np.array(d))


@pytest.mark.parametrize("beta,width", [(0.5, 0.1), (0.25, 0.2), (2.0, 0.1)])
def test_local_variance_policy(slide, P, beta, width):
    st = state(slide, P); U = st.unprofiled
    s = local_variance_score(slide, P, U, beta, width)
    assert build_policy("local_variance", beta=beta, lengthscale_frac=width).select(st) == U[np.argmax(s)]


def test_local_variance_sequence(slide):
    """A whole run, first pick (nearest the centroid) included."""
    pol = build_policy("local_variance", beta=0.5); sim = AcquisitionSimulator(slide, None, 0.2); st = sim.reset()
    c = slide.region_coords; mine = [int(np.argmin(np.linalg.norm(c - c.mean(0), axis=1)))]
    while len(mine) < 32:
        U = np.setdiff1d(np.arange(160), mine)
        mine.append(int(U[np.argmax(local_variance_score(slide, mine, U, 0.5, 0.1))]) if len(mine) > 1 else
                    int(U[np.argmax([np.linalg.norm(c[i] - c[mine[0]]) for i in U])]))
    while not sim.done:
        st = sim.reveal(pol.select(st))
    assert sim.profiled == mine


def test_gaussian_process_placement(slide):
    """Variance-greedy maximises v(i | measured); MI-greedy maximises v(i | measured) / v(i | all other regions)."""
    F = _joint_features(slide, 64); N = len(F)
    d = [np.linalg.norm(F[i] - F[j]) for i, j in itertools.combinations(range(N), 2)]
    K = np.array([[np.exp(-np.sum((F[i] - F[j]) ** 2) / (2 * np.median(d) ** 2)) for j in range(N)] for i in range(N)])

    def var(i, S, noise_on_i=0.0):
        S = list(S)
        if not S:
            return K[i, i] + noise_on_i
        return K[i, i] + noise_on_i - K[i, S] @ np.linalg.solve(K[np.ix_(S, S)] + 0.01 * np.eye(len(S)), K[S, i])
    rest = [var(i, [j for j in range(N) if j != i], 0.01) for i in range(N)]
    for mi in (False, True):
        eng = _GreedyEngine(slide, mi, 1.0, 1e-2, 64); eng.extend(12); S = []
        for _ in range(12):
            crit = {i: var(i, S) / (rest[i] if mi else 1.0) for i in range(N) if i not in S}
            S.append(max(crit, key=crit.get))
        assert eng.order[:12] == S


def test_diversity_sampler(slide, P):
    F = np.hstack([slide.image_embeddings.astype(float), unit_box(slide)]); st = state(slide, P)
    s = [min(np.linalg.norm(F[i] - F[j]) for j in P) for i in st.unprofiled]
    assert build_policy("diversity").select(st) == st.unprofiled[np.argmax(s)]


def test_simple_designs(slide, P):
    """Grid, k-means, one-shot, and the ROI-seeking sampler; first picks of the grid and residual policies."""
    from sklearn.cluster import KMeans
    st, c, X, Y = state(slide, P), slide.region_coords, slide.image_embeddings, slide.expression.astype(float); U = st.unprofiled
    d = np.array([min(np.linalg.norm(c[i] - c[j]) for j in P) for i in U])
    assert build_policy("grid").select(st) == U[np.argmax(d)]
    empty = state(slide, np.array([], int))
    assert build_policy("grid").select(empty) == np.argmin(np.linalg.norm(c - c.mean(0), axis=1))
    typical = np.argmax([np.mean([X[i] @ X[j] for j in range(160)]) for i in range(160)])
    assert build_policy("residual", imputer=build_imputer("graphflow")).select(empty) == typical

    km = KMeans(40, random_state=0, n_init=10).fit(X); size = np.bincount(km.labels_)
    near = {k: min(np.flatnonzero(km.labels_ == k), key=lambda i: np.linalg.norm(X[i] - km.cluster_centers_[k])) for k in range(40)}
    pol = build_policy("kmeans"); pol.select(empty)
    assert set(pol._order[:40]) == set(near.values()) and all(np.diff([size[km.labels_[i]] for i in pol._order[:40]]) <= 0)

    km = KMeans(8, random_state=0, n_init=10).fit(X); size = np.bincount(km.labels_)
    s = z(np.array([1 / size[k] for k in km.labels_])) + z(np.array([np.linalg.norm(X[i] - km.cluster_centers_[km.labels_[i]]) for i in range(160)]))
    assert build_policy("oneshot").select(empty) == np.argmax(s)

    ell = 0.1 * np.linalg.norm(c.max(0) - c.min(0)); sig = np.abs(Y[P] - Y[P].mean(0)).mean(1)
    s = z(np.array([sum(np.exp(-np.sum((c[i] - c[j]) ** 2) / (2 * ell ** 2)) * q for j, q in zip(P, sig)) for i in U])) + 0.5 * z(d)
    assert build_policy("roi_seeking").select(st) == U[np.argmax(s)]


def test_feasible_design():
    """For each study, the design with the best mean over all slides of the other studies."""
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
    from stage4_analysis import POOL, feasible
    rng = np.random.default_rng(2); study = list("aabccdeef"); v = {p: rng.normal(size=9) for p in POOL}
    want = [v[max(POOL, key=lambda p: np.mean([v[p][k] for k in range(9) if study[k] != study[i]]))][i] for i in range(9)]
    assert np.allclose(feasible(v, study), want)


def test_location_aware_imputer(slide, P):
    imp = build_imputer("spatial_gp"); phi = build_imputer("graphflow")._rff(slide)
    phi = phi / np.linalg.norm(phi, axis=1, keepdims=True); c = slide.region_coords; N, n = len(c), len(P)
    pitch = np.median([min(np.linalg.norm(c[i] - c[j]) for j in range(N) if j != i) for i in range(N)])
    dist = np.array([[np.linalg.norm(a - b) for b in c] for a in c]) / pitch
    Y = slide.expression[P].astype(float); T = np.setdiff1d(np.arange(N), P)
    for g in (0, 7):
        mu, sd = Y[:, g].mean(), Y[:, g].std(); y = (Y[:, g] - mu) / sd
        preds, logw = [], []
        for w in (0, .25, .5, .75, 1):
            for ell in (1, 2, 4, 8):                             # w = 0 repeats the same model 4 times, each at weight 1/4
                a = np.sqrt(3) * dist / ell
                k = (1 - w) * phi @ phi.T + w * (1 + a) * np.exp(-a)
                for tau in (.05, .2, .5, .8, .95):
                    C = (1 - tau) * k[np.ix_(P, P)] + tau * np.eye(n)
                    preds.append((1 - tau) * k[np.ix_(T, P)] @ np.linalg.solve(C, y))
                    s2 = y @ np.linalg.solve(C, y) / n           # signal variance at its maximum-likelihood value
                    logw.append(-0.5 * n * np.log(s2) - 0.5 * np.linalg.slogdet(C)[1])
        q = np.exp(np.array(logw) - max(logw)); q /= q.sum()
        assert np.allclose(mu + sd * q @ np.array(preds), imp.predict(slide, P, T)[:, g], atol=1e-6)


def test_scores(slide):
    y = slide.expression.astype(float); rng = np.random.default_rng(0); yhat = y + rng.normal(size=y.shape); H = slide.hvg_idx
    r = np.mean([np.corrcoef(y[:, g], yhat[:, g])[0, 1] for g in H])
    assert np.isclose(metrics.evaluate(y, yhat, H)["pcc_top50"], r)
    c = slide.region_coords; h = []
    for i in range(len(c)):
        near = sorted((j for j in range(len(c)) if j != i), key=lambda j: np.linalg.norm(c[i] - c[j]))[:8]
        h.append(np.mean([np.mean((y[near, g] - y[near, g].mean()) ** 2) for g in H]))
    assert np.allclose(metrics.local_heterogeneity(y, c, H), h)
    T = np.flatnonzero(h >= np.quantile(h, 0.8)); S = rng.choice(160, 30, replace=False)
    assert len(T) == 32 and np.isclose(metrics.detection_recall(S, np.isin(np.arange(160), T)), len(set(S) & set(T)) / len(T))


def test_ablations_and_hybrid(slide, P):
    st = state(slide, P); perm = FeedbackAblation(build_policy("local_variance"), "permute")._shadow_slide(slide)
    assert sorted(map(tuple, perm.expression)) == sorted(map(tuple, slide.expression))
    const = FeedbackAblation(build_policy("local_variance"), "constant")._shadow_slide(slide)
    assert np.allclose(const.expression, slide.expression.mean(0))
    hyb = HybridPolicy(build_policy("grid"), build_policy("local_variance"), 0.8)
    sim = AcquisitionSimulator(slide, None, 13 / 160); s = sim.reset()
    while not sim.done:
        s = sim.reveal(hyb.select(s))
    g = AcquisitionSimulator(slide, None, 13 / 160); s = g.reset(); pol = build_policy("grid")
    while not g.done:
        s = g.reveal(pol.select(s))
    k = math.ceil(0.8 * 13)
    U = np.setdiff1d(np.arange(160), sim.profiled[:k])
    assert sim.profiled[:k] == g.profiled[:k]
    assert sim.profiled[k] == U[np.argmax(local_variance_score(slide, sim.profiled[:k], U, 0.5, 0.1))]


def test_sign_flip_test_and_holm():
    x = np.random.default_rng(1).normal(.3, 1, 12); study = [0, 0, 1, 2, 2, 3, 4, 5, 6, 7, 8, 8]
    S = [sum(v for v, s in zip(x, study) if s == k) for k in range(9)]
    p = np.mean([abs(np.dot(sg, S)) >= abs(sum(S)) - 1e-12 for sg in itertools.product([-1, 1], repeat=9)])
    assert np.isclose(stats.signflip_p(x, study), p)
    q = [.01, .04, .03]
    assert np.allclose(stats.holm(q), [.03, .06, .06])
