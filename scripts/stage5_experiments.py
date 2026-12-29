"""
Stage-5 experiments (registered_plans/stage5.md), 22 slides. Part E: the stage-4 selections and a grid-then-local-
variance hybrid, scored on the stage-4 common withheld set under two imputers, GraphFlow and a location-aware Gaussian
process. Part C: positive control with injected tissue variation that only measured values reveal. Part G: how local
GraphFlow's graph is. The first slide must reproduce its committed stage-4 scores before the run continues.
Writes results/stage5_runs.json after every step; rerun the same command to resume after an interruption.
Run: python -u scripts/stage5_experiments.py           (--smoke: two small synthetic slides, nothing kept)
"""
import os, sys, json, time, argparse, zlib, tempfile
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))
from dataclasses import replace
from pathlib import Path
import numpy as np

import stage4_experiments as s4
from stare import config, metrics
from stare.imputer import build_imputer
from stare.policies import build_policy, FeedbackAblation, HybridPolicy, LocalVarianceGramPolicy
from stare.simulator import AcquisitionSimulator
from stare.slides import load_ci_slides

log = s4.log
BUDGETS, POOL = s4.BUDGETS, s4.POOL
IMPUTERS = ["graphflow", "spatial_gp"]
PREFIX = ["grid", "var_greedy", "mi_greedy", "oneshot", "diversity", "residual", "residual_perm",
          "local_variance", "local_variance_perm"]      # budget-free rules: one 20% run, scored at each prefix
PER_BUDGET = ["kmeans", "grid_lv", "grid_lv_perm", "hyb_rec"]
C_ALPHAS, C_BUDGET, C_GENES, C_ELL, C_AREA, C_DISCS = [2.0, 4.0, 8.0], "0.100", 20, 1.0, 0.20, 2
GATE_TOL = 0.005
OUT = Path(config.RESULTS_ROOT) / "stage5_runs.json"
PICKS = Path(config.CACHE_ROOT) / "stage5"


def make(name, b, imp):
    if name.endswith("_perm"):
        return FeedbackAblation(make(name[:-5], b, imp), "permute", seed=s4.PERM_SEED)
    if name == "local_variance":
        return LocalVarianceGramPolicy(beta=0.5, lengthscale_frac=0.1)
    if name == "grid_lv":
        return HybridPolicy(build_policy("grid"), make("local_variance", b, imp), 0.5)
    if name == "diversity":
        return build_policy("diversity")
    return s4.make(name, b, imp)


def selections(sub, imp, name, b, n, tag):
    """Picks (indices into sub), stored on disk so an interrupted run does not repeat them."""
    f = PICKS / f"{tag}_{name}_{n}.json"
    if f.exists():
        return np.array(json.loads(f.read_text()), dtype=int)
    p = s4.select(sub, imp, make(name, b, imp), n)
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps([int(i) for i in p]))
    return p


def top_genes(slide):
    """The slide with only its evaluation genes. Both imputers treat genes independently, so scores are unchanged."""
    return replace(slide, expression=slide.expression[:, slide.hvg_idx], hvg_idx=np.arange(len(slide.hvg_idx)))


def score(top, imps, prof, h, extra=None):
    out, truth = {}, top.expression[h]
    sim = AcquisitionSimulator(top, imps["graphflow"], len(prof) / top.n_regions)
    sim.reset(); st = sim.reveal([int(i) for i in prof])
    pred = {"graphflow": imps["graphflow"].impute(st)[np.searchsorted(st.unprofiled, h)],
            "spatial_gp": imps["spatial_gp"].predict(top, st.profiled, h)}
    for k, p in pred.items():
        r = metrics.per_gene_pcc(truth, p)
        out[k] = {"pcc": float(np.nanmean(r)), "mse": float(np.mean((truth - p) ** 2))}
        if extra is not None:
            out[k]["pcc_injected"] = float(np.nanmean(r[extra]))
    out["spatial_gp"].update(imps["spatial_gp"].last_weights or {})
    return out


def part_E(slide, i, lab, res, save, imps):
    h, sel = s4.holdout(slide.n_regions, i)
    sub, top, flow = s4.subslide(slide, sel), top_genes(slide), imps["graphflow"]
    het = metrics.local_heterogeneity(slide.expression, slide.region_coords, slide.hvg_idx)
    roi = het >= np.quantile(het, s4.ROI_QUANTILE)
    cells = res.setdefault("E", {}).setdefault(lab, {})
    N = {b: int(round(float(b) * slide.n_regions)) for b in BUDGETS}
    tag = lab.replace(":", "_")
    for name in PREFIX + PER_BUDGET:
        if all(name in cells.get(b, {}) for b in BUDGETS):
            continue
        t0 = time.time()
        full = selections(sub, flow, name, BUDGETS[-1], N[BUDGETS[-1]], tag) if name in PREFIX else None
        for b in BUDGETS:
            p = full[:N[b]] if full is not None else selections(sub, flow, name, b, N[b], tag)
            picks = sel[p]
            cell = score(top, imps, picks, h)
            cell["recall"] = float(roi[picks].sum() / max(roi[sel].sum(), 1))
            cells.setdefault(b, {})[name] = cell
        save(); log(f"    E {name}: {time.time() - t0:.0f}s")


def injected(slide, alpha):
    """Add C_GENES genes that vary over about one region pitch inside two discs covering about 20% of the slide,
    with standard deviation alpha times the median of the top-50 genes there, and recompute the top-50 genes."""
    from scipy import sparse
    from scipy.spatial import cKDTree
    rng = np.random.default_rng(zlib.crc32(str(slide.patient_id).encode()) + config.SEED + 5)
    co = slide.region_coords.astype(np.float64); R = len(co)
    tree = cKDTree(co); pitch = float(np.median(tree.query(co, k=2)[0][:, 1]))
    D = tree.sparse_distance_matrix(tree, 4 * C_ELL * pitch, output_type="coo_matrix")
    A = sparse.csr_matrix((np.exp(-D.data ** 2 / (2 * (C_ELL * pitch) ** 2)), (D.row, D.col)), shape=(R, R)) + sparse.eye(R)
    f = A @ rng.normal(size=(R, C_GENES)); f = (f - f.mean(0)) / f.std(0)
    inside, m = np.zeros(R), int(round(C_AREA * R / C_DISCS))
    for c in rng.choice(R, C_DISCS, replace=False):
        d = np.linalg.norm(co - co[c], axis=1)
        inside = np.maximum(inside, d <= np.partition(d, m)[m])
    X = slide.expression.astype(np.float32)
    ref = float(np.median(X[:, slide.hvg_idx].std(0)))
    new = ref * (alpha * inside[:, None] * f + 0.1 * rng.normal(size=f.shape))
    Xa = np.concatenate([X, new.astype(np.float32)], 1)
    hvg = np.argsort(Xa.var(0))[::-1][:config.N_HVG].astype(int)
    return replace(slide, expression=Xa, hvg_idx=hvg), np.flatnonzero(hvg >= X.shape[1])


def part_C(slide, i, lab, res, save, imps):
    h, sel = s4.holdout(slide.n_regions, i)
    n, flow, tag = int(round(float(C_BUDGET) * slide.n_regions)), imps["graphflow"], lab.replace(":", "_")
    for alpha in C_ALPHAS:
        cell = res.setdefault("C", {}).setdefault(lab, {}).setdefault(f"{alpha:g}", {})
        todo = [x for x in POOL + ["residual", "grid_lv", "grid_lv_perm"] if x not in cell]
        if not todo:
            continue
        t0 = time.time()
        sl, pos = injected(slide, alpha)
        sub, top = s4.subslide(sl, sel), top_genes(sl)
        for name in todo:
            # fixed designs read only the image and layout, so their part-E selections apply unchanged
            p = selections(sub, flow, name, C_BUDGET, n, tag if name in POOL else f"{tag}_a{alpha:g}")
            cell[name] = score(top, imps, sel[p], h, pos if len(pos) else None)
        cell["_injected_in_top50"] = int(len(pos))
        save(); log(f"    C alpha {alpha:g}: {time.time() - t0:.0f}s")


def part_G(slide, lab, res, save, imps):
    """Share of GraphFlow's edges that join regions within two pitches, against the share for random pairs."""
    if lab in res.setdefault("G", {}):
        return
    A = imps["graphflow"]._adjacency(slide).tocoo()
    co = slide.region_coords.astype(np.float64); pitch = imps["spatial_gp"]._pitch(slide)
    rng = np.random.default_rng(config.SEED); q = rng.integers(0, len(co), size=(200000, 2)); q = q[q[:, 0] != q[:, 1]]
    d = np.linalg.norm(co[A.row] - co[A.col], axis=1) / pitch
    dr = np.linalg.norm(co[q[:, 0]] - co[q[:, 1]], axis=1) / pitch
    res["G"][lab] = {"edges_within_2_pitches": float(np.mean(d <= 2.001)), "random_pairs_within_2_pitches": float(np.mean(dr <= 2.001)),
                     "median_edge_pitches": float(np.median(d)), "median_random_pitches": float(np.median(dr))}
    save(); log(f"    G {res['G'][lab]}")


def gate(res, lab):
    """The GraphFlow scores of the shared policies must match the committed stage-4 values."""
    ref = json.loads((Path(config.RESULTS_ROOT) / "stage4_runs.json").read_text(encoding="utf-8"))["E"][lab]
    diffs = {f"{b} {p}": abs(res["E"][lab][b][p]["graphflow"]["pcc"] - ref[b][p]["pcc"])
             for b in BUDGETS for p in POOL + ["residual", "residual_perm", "hyb_rec"]}
    diffs.update({f"{b} local_variance recall": abs(res["E"][lab][b]["local_variance"]["recall"] - ref[b]["local_variance"]["recall"])
                  for b in s4.DET_BUDGETS})
    worst = max(diffs, key=diffs.get)
    res.setdefault("gate", {})[lab] = {"max_abs_diff": diffs[worst], "where": worst}
    log(f"    gate: largest difference from stage 4 is {diffs[worst]:.2g} ({worst})")
    return diffs[worst] <= GATE_TOL


def smoke_slides():
    import stage5_control as sc
    out = []
    for s in (1, 2):
        sl = sc.make_slide(s, 1.0, 2.0)
        out.append(replace(sl, patient_id=f"smoke{s}", expression=np.log1p(np.clip(sl.expression + 2, 0, None))))
    return out, ["smoke:1", "smoke:2"], {"clusters": ["a", "b"], "strata": ["s", "s"]}


def main():
    global OUT, PICKS
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--slides", type=int, default=None, help="only the first N slides")
    args = ap.parse_args()
    if args.smoke:
        tmp = Path(tempfile.mkdtemp()); OUT, PICKS, config.CACHE_ROOT = tmp / "runs.json", tmp / "picks", tmp / "cache"
        slides, labels, group = smoke_slides()
    else:
        slides, labels, group = load_ci_slides(log=log)
    res = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {}
    res.update({"slides": labels, "grouping": {k: group[k] for k in ("clusters", "strata")}, "imputers": IMPUTERS,
                "holdout": s4.HOLDOUT, "rec_rule": s4.REC_RULE, "perm_seed": s4.PERM_SEED,
                "control": {"alphas": C_ALPHAS, "budget": C_BUDGET, "genes": C_GENES, "ell_pitches": C_ELL, "area": C_AREA}})

    def save():
        t = OUT.with_suffix(".tmp"); t.write_text(json.dumps(res, indent=1), encoding="utf-8"); os.replace(t, OUT)

    start = time.time()
    for i, (slide, lab) in enumerate(list(zip(slides, labels))[:args.slides]):
        log(f"[{i + 1}/{len(slides)}] {lab} ({slide.n_regions} regions, {slide.expression.shape[1]} genes), {(time.time() - start) / 60:.0f} min so far")
        imps = {k: build_imputer(k) for k in IMPUTERS}
        part_G(slide, lab, res, save, imps)
        part_E(slide, i, lab, res, save, imps)
        if not args.smoke:
            ok = gate(res, lab); save()
            if i == 0 and not ok:
                log("STOP: the first slide does not reproduce stage 4, so nothing further was run. Send this output back.")
                sys.exit(1)
        part_C(slide, i, lab, res, save, imps)
    save()
    done = sum(l in res.get("C", {}) and len(res["C"][l]) == len(C_ALPHAS) for l in labels)
    log(f"[write] {OUT}; {done}/{len(labels)} slides complete")


if __name__ == "__main__":
    main()
