"""
Stage-5 reconstruction positive control (registered_plans/stage5.md): synthetic slides in which some tissue varies
in a way the image cannot predict and only measured values reveal. The same selections are scored under both imputers
on a common withheld 20%. Writes results/stage5_control.json.
Run: python -u scripts/stage5_control.py        (--dev uses the development seeds and writes nothing)
"""
import os, sys, json, argparse
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
import numpy as np

from stare import config, metrics, stats
from stare.imputer import build_imputer
from stare.policies import build_policy, FeedbackAblation, HybridPolicy
from stare.simulator import AcquisitionSimulator, Slide

SIDE, BUDGET, HOLDOUT = 30, 0.10, 0.20
G, N_IMG, N_HID = 120, 30, 50
ELLS, AMPS = [1.0, 1.5], [0.0, 1.0, 2.0, 3.0]
FIXED = ["grid", "kmeans", "var_greedy", "mi_greedy"]
ARMS = FIXED + ["residual", "grid_lv", "grid_lv_perm"]
IMPUTERS = ["graphflow", "spatial_gp"]
DEV_SEEDS, SEEDS = range(3000, 3008), range(5000, 5024)


def smooth_field(d2, ell, n, rng):
    """n unit-variance fields: white noise smoothed with a Gaussian kernel of width ell (region pitches)."""
    f = np.exp(-d2 / (2 * ell ** 2)) @ rng.normal(size=(d2.shape[0], n))
    return (f - f.mean(0)) / f.std(0)


def make_slide(seed, ell, amp, frac=0.2, n_blobs=2):
    """30 image-predictable genes, 40 smooth genes, and 50 genes with extra short-range variation of amplitude
    amp inside two randomly placed discs covering about 20% of the slide."""
    rng = np.random.default_rng(seed)
    gx, gy = np.meshgrid(np.arange(SIDE), np.arange(SIDE))
    xy = np.stack([gx.ravel(), gy.ravel()], 1).astype(float); R = len(xy)
    d2 = ((xy[:, None] - xy[None]) ** 2).sum(2)
    m = smooth_field(d2, 3.0, 8, rng)
    emb = m @ rng.normal(size=(8, config.IMAGE_EMB_DIM)) + 0.5 * rng.normal(size=(R, config.IMAGE_EMB_DIM))
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    r, s = np.sqrt(frac * R / (n_blobs * np.pi)), np.zeros(R)
    for c in rng.choice(R, n_blobs, replace=False):
        s = np.maximum(s, 1 / (1 + np.exp((np.sqrt(d2[c]) - r) / 0.7)))
    n_bg = G - N_IMG - N_HID
    X = np.concatenate([
        m @ rng.normal(size=(8, N_IMG)) * 0.5 + 0.3 * rng.normal(size=(R, N_IMG)),
        amp * s[:, None] * smooth_field(d2, ell, N_HID, rng) + 0.5 * smooth_field(d2, 4.0, N_HID, rng)
        + 0.2 * rng.normal(size=(R, N_HID)),
        0.5 * smooth_field(d2, 4.0, n_bg, rng) + 0.3 * rng.normal(size=(R, n_bg))], 1)
    hvg = np.argsort(X.var(0))[::-1][:config.N_HVG].astype(int)
    return Slide("synth", xy * config.REGION_UM, emb.astype(np.float32), X.astype(np.float32), hvg)


def make_policy(name, imp):
    if name.endswith("_perm"):
        return FeedbackAblation(make_policy(name[:-5], imp), "permute", seed=1)
    if name == "grid_lv":
        return HybridPolicy(build_policy("grid"), build_policy("local_variance", beta=0.5), 0.5)
    return build_policy(name, **({"imputer": imp} if name == "residual" else {}))


def one(seed):
    """Every setting for one seed. The image and layout depend only on the seed, so the image-based steps (k-means,
    placement kernels, image components) are computed once and shared."""
    base = make_slide(seed, ELLS[0], AMPS[0]); R = base.n_regions
    hold = np.sort(np.random.default_rng([config.SEED, seed]).choice(R, int(HOLDOUT * R), replace=False))
    sel = np.setdiff1d(np.arange(R), hold); n = int(round(BUDGET * R))
    co, emb = base.region_coords[sel], base.image_embeddings[sel]
    flow, gp, rows = build_imputer("graphflow"), build_imputer("spatial_gp"), []
    for ell in ELLS:
        for amp in AMPS:
            sl = make_slide(seed, ell, amp)
            assert np.array_equal(sl.image_embeddings, base.image_embeddings)
            sub = replace(sl, region_coords=co, image_embeddings=emb, expression=sl.expression[sel])
            top = replace(sl, region_coords=base.region_coords, image_embeddings=base.image_embeddings,
                          expression=sl.expression[:, sl.hvg_idx], hvg_idx=np.arange(len(sl.hvg_idx)))
            out = {}
            for arm in ARMS:
                sim = AcquisitionSimulator(sub, flow, n / len(sel)); st = sim.reset(); pol = make_policy(arm, flow)
                assert sim.budget == n
                while not sim.done:
                    st = sim.reveal(pol.select(st))
                prof = sel[np.array(sim.profiled)]
                full = AcquisitionSimulator(top, flow, n / R); full.reset(); st = full.reveal([int(i) for i in prof])
                pred = {"graphflow": flow.impute(st)[np.searchsorted(st.unprofiled, hold)],
                        "spatial_gp": gp.predict(top, prof, hold)}
                out[arm] = {k: float(np.nanmean(metrics.per_gene_pcc(top.expression[hold], v))) for k, v in pred.items()}
            rows.append({"seed": seed, "ell": ell, "amp": amp, "pcc": out})
    return rows


def summarise(rows):
    res = []
    for ell in ELLS:
        for amp in AMPS:
            sub = sorted((r for r in rows if r["ell"] == ell and r["amp"] == amp), key=lambda r: r["seed"])
            for imp in IMPUTERS:
                v = {a: np.array([r["pcc"][a][imp] for r in sub]) for a in ARMS}
                best = np.max([v[a] for a in FIXED], 0)
                for name, x in [("grid_lv - best fixed", v["grid_lv"] - best), ("grid_lv - grid", v["grid_lv"] - v["grid"]),
                                ("grid_lv - permuted", v["grid_lv"] - v["grid_lv_perm"]), ("residual - best fixed", v["residual"] - best)]:
                    lo, hi = stats.bootstrap_ci(x, B=config.CI_BOOTSTRAP, seed=config.CI_SEED)
                    res.append({"ell": ell, "amp": amp, "imputer": imp, "margin": name, "mean": float(x.mean()), "ci95": [lo, hi],
                                "p": float(stats.signflip_p(x)), "n_pos": int((x > 0).sum()), "n": int(x.size),
                                "best_fixed_pcc": float(best.mean())})
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", action="store_true"); ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    seeds = DEV_SEEDS if args.dev else SEEDS
    with ProcessPoolExecutor(args.workers) as ex:
        rows = [r for part in ex.map(one, seeds) for r in part]
    summary = summarise(rows)
    for r in summary:
        print(f"ell={r['ell']} amp={r['amp']} {r['imputer']:10s} {r['margin']:22s} {r['mean']:+.3f} "
              f"[{r['ci95'][0]:+.3f}, {r['ci95'][1]:+.3f}] {r['n_pos']}/{r['n']} p={r['p']:.2g} (fixed {r['best_fixed_pcc']:.3f})")
    if not args.dev:
        out = Path(config.RESULTS_ROOT) / "stage5_control.json"
        out.write_text(json.dumps({"budget": BUDGET, "holdout": HOLDOUT, "seeds": list(seeds), "summary": summary, "runs": rows},
                                  indent=1), encoding="utf-8")
        print(f"[write] {out}")


if __name__ == "__main__":
    main()
