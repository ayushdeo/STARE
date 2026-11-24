"""
Post hoc checks of stage-2 inference (Appendix F): a bootstrap that repeats the feasible selection inside each
resample, and a fixed MI-greedy comparator; writes results/stage2_comparator_inference.json.
"""
import os, sys, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from pathlib import Path
import numpy as np
from stare import config, stats

RES = Path(config.RESULTS_ROOT)
BUD = ["0.005", "0.010", "0.020", "0.050", "0.100", "0.200"]
DET = ["0.020", "0.050", "0.100", "0.200"]


def main():
    R = json.loads((RES / "stage2_runs.json").read_text(encoding="utf-8"))
    L, CL, POOL, A = R["slides"], np.asarray(R["grouping"]["clusters"], dtype=object), R["na_pool"], R["A"]
    studies = sorted(set(CL.tolist()), key=str)
    sidx = np.array([studies.index(c) for c in CL])
    col = lambda b, p, m: np.array([A[l][b][p][m] for l in L], float)
    rng = np.random.default_rng(config.CI_SEED)
    BOOT = config.CI_BOOTSTRAP

    def sel_aware_ci(policy_vals, pool_vals):
        """policy_vals (n,), pool_vals (r, n). Returns point estimate (feasible) and selection-aware 95% CI."""
        k = len(studies)
        P = np.array([policy_vals[sidx == s].sum() for s in range(k)])
        S = np.array([[pv[sidx == s].sum() for s in range(k)] for pv in pool_vals])
        N = np.array([(sidx == s).sum() for s in range(k)], float)

        def estimate(m):
            tot_S, tot_N = S @ m, N @ m
            other = (tot_S[:, None] - S * m[None, :]) / np.clip(tot_N - N * m, 1e-12, None)[None, :]
            choice = other.argmax(0)
            comp = S[choice, np.arange(k)]
            return float((m * (P - comp)).sum() / (N @ m))
        point = estimate(np.ones(k))
        reps = np.array([estimate(np.bincount(rng.integers(0, k, k), minlength=k).astype(float)) for _ in range(BOOT)])
        lo, hi = np.percentile(reps, [2.5, 97.5])
        return point, (float(lo), float(hi))

    def fixed(x):
        lo, hi = stats.cluster_bootstrap_ci(x, CL, B=BOOT, alpha=0.05, seed=config.CI_SEED)
        return {"mean": float(np.mean(x)), "ci95": [lo, hi], "p": float(stats.signflip_p(x, CL))}

    rows = []
    for b in BUD:
        rg = col(b, "residual", "pcc")
        pool = np.vstack([col(b, p, "pcc") for p in POOL])
        pt, ci = sel_aware_ci(rg, pool)
        rows.append({"q": "RQ1", "margin": "residual - comparator (PCC)", "budget": b, "feasible_point": pt, "feasible_ci_selection_aware": ci,
                     "vs_mi_greedy": fixed(rg - col(b, "mi_greedy", "pcc")), "vs_kmeans": fixed(rg - col(b, "kmeans", "pcc"))})
    for b in DET:
        vg = col(b, "local_variance", "recall")
        pool = np.vstack([col(b, p, "recall") for p in POOL])
        pt, ci = sel_aware_ci(vg, pool)
        rows.append({"q": "RQ2", "margin": "local-variance - comparator (recall)", "budget": b, "feasible_point": pt,
                     "feasible_ci_selection_aware": ci, "vs_mi_greedy": fixed(vg - col(b, "mi_greedy", "recall")),
                     "vs_kmeans": fixed(vg - col(b, "kmeans", "recall"))})
    extra = []
    for b in DET:
        vg = col(b, "local_variance", "recall")
        extra.append(stats.signflip_p(vg - col(b, "local_variance_perm", "recall"), CL))
        extra.append(stats.signflip_p(vg - col(b, "diversity", "recall"), CL))
    pv = [r["vs_mi_greedy"]["p"] for r in rows] + extra
    holm = stats.holm(pv)
    for r, h in zip(rows, holm):
        r["vs_mi_greedy"]["p_holm18"] = h
    out = {"status": "post hoc check of stage-2 comparator inference", "rows": rows}
    (RES / "stage2_comparator_inference.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[write] {RES / 'stage2_comparator_inference.json'}")
    for r in rows:
        m, k = r["vs_mi_greedy"], r["vs_kmeans"]
        print(f"{r['q']} {r['budget']}: feasible {r['feasible_point']:+.4f} sel-aware CI [{r['feasible_ci_selection_aware'][0]:+.4f}, {r['feasible_ci_selection_aware'][1]:+.4f}] | "
              f"vs MI {m['mean']:+.4f} [{m['ci95'][0]:+.4f}, {m['ci95'][1]:+.4f}] p={m['p']:.2g} pH={m['p_holm18']:.2g} | "
              f"vs kmeans {k['mean']:+.4f} p={k['p']:.2g}")


if __name__ == "__main__":
    main()
