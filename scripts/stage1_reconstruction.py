"""
Stage 1: reconstruction accuracy on the 22 slides for the non-adaptive and sequential fixed designs; writes
results/stage1_reconstruction_<imputer>.json.  Run: python -u scripts/stage1_reconstruction.py [--imputers graphflow]
"""
import os
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")
import sys
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass
import json, pickle, time
from pathlib import Path

from stare import config, stats
from stare.simulator import AcquisitionSimulator
from stare.imputer import build_imputer
from stare.slides import load_ci_slides
from stare.policies import build_policy

NEEDS_IMPUTER = {"error_reduction"}
POLICIES = {
    "random":                ("random", {}, True),
    "grid":                  ("grid", {}, False),
    "kmeans":                ("kmeans", {}, False),
    "oneshot": ("oneshot", {}, False),
    "var_greedy":            ("var_greedy", {}, False),
    "mi_greedy":             ("mi_greedy", {}, False),
    "error_reduction":      ("error_reduction", {}, False),
    "max_uncertainty":  ("error_reduction", {"criterion": "uncertainty",
                                            "use_image": False, "use_spatial": False}, False),
    "no_measurement_ablation":    ("error_reduction", {"use_measured": False}, False),
}
NON_ADAPTIVE = ["grid", "kmeans", "oneshot", "var_greedy", "mi_greedy"]


def log(m): print(m, flush=True)


GROUPING = {}


def play_slide(slide, imputer, pn, bf, pkw, seed=None):
    """pcc_top50 for one (slide, policy, budget). Random is averaged over RANDOM_SEEDS by the caller."""
    pk = dict(pkw)
    if pn in NEEDS_IMPUTER:
        pk.setdefault("imputer", imputer)
    if seed is not None:
        pk["seed"] = seed
    sim = AcquisitionSimulator(slide, imputer, bf)
    pol = build_policy(pn, **pk)
    st = sim.reset()
    while not sim.done:
        st = sim.reveal(pol.select(st))
    return float(sim.score()["pcc_top50"])


def run_imputer(imputer_name, slides, slide_labels, budgets):
    imputer = build_imputer(imputer_name)
    log(f"\n########## IMPUTER = {imputer_name} | {len(slides)} slides ##########")
    per_slide = {name: {f"{b:.3f}": [] for b in budgets} for name in POLICIES}
    for si, slide in enumerate(slides):
        for b in budgets:
            bkey = f"{b:.3f}"
            for name, (pn, pkw, stoch) in POLICIES.items():
                t0 = time.time()
                if stoch:
                    vals = [play_slide(slide, imputer, pn, b, pkw, seed=s) for s in config.RANDOM_SEEDS]
                    v = float(sum(vals) / len(vals))
                else:
                    v = play_slide(slide, imputer, pn, b, pkw)
                per_slide[name][bkey].append(v)
            log(f"  slide {si+1}/{len(slides)} [{slide_labels[si]}] budget {bkey} done ({time.time()-t0:.1f}s/policy-last)")

    import numpy as np
    margins = {}
    for b in budgets:
        bkey = f"{b:.3f}"
        err_red = np.array(per_slide["error_reduction"][bkey])
        mi = np.array(per_slide["mi_greedy"][bkey])
        adapt = np.array(per_slide["max_uncertainty"][bkey])
        varg = np.array(per_slide["var_greedy"][bkey])
        ablate = np.array(per_slide["no_measurement_ablation"][bkey])
        best_na = np.max(np.vstack([per_slide[n][bkey] for n in NON_ADAPTIVE]), axis=0)
        margins[bkey] = {
            "error_reduction_vs_mi_greedy": stats.paired_margin_summary(err_red, mi, config.CI_BOOTSTRAP, config.CI_ALPHA, config.CI_SEED, **GROUPING),
            "error_reduction_vs_best_nonadaptive": stats.paired_margin_summary(err_red, best_na, config.CI_BOOTSTRAP, config.CI_ALPHA, config.CI_SEED, **GROUPING),
            "adaptive_vs_var": stats.paired_margin_summary(adapt, varg, config.CI_BOOTSTRAP, config.CI_ALPHA, config.CI_SEED, **GROUPING),
            "error_reduction_vs_no_measurement_ablation": stats.paired_margin_summary(err_red, ablate, config.CI_BOOTSTRAP, config.CI_ALPHA, config.CI_SEED, **GROUPING),
        }
        m = margins[bkey]["error_reduction_vs_best_nonadaptive"]
        log(f"  [{imputer_name}] budget {bkey}: err_red-best_nonadapt mean={m['mean']} "
            f"CI95={m['ci95']} excl0={m['ci_excludes_zero']} sign={m['n_pos']}/{m['n_pos']+m['n_neg']} p={m['sign_p']}")

    win_budgets = [b for b in margins if margins[b]["error_reduction_vs_best_nonadaptive"]["ci_excludes_zero"]
                   and margins[b]["error_reduction_vs_best_nonadaptive"]["mean"] > 0]
    out = Path(config.RESULTS_ROOT) / f"stage1_reconstruction_{imputer_name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "imputer": imputer_name, "tissues": config.CI_TISSUES, "slides": slide_labels, "grouping": GROUPING, "region_mode": config.REGION_MODE,
        "budgets": [f"{b:.3f}" for b in budgets], "metric": "pcc_top50",
        "per_slide": per_slide, "margins": margins,
        "win_budgets_error_reduction_vs_best_nonadaptive": win_budgets,
    }, indent=2), encoding="utf-8")
    log(f"[write] {out}  | WIN budgets (err_red>best non-adaptive, CI excl 0): {win_budgets or 'NONE'}")
    return imputer_name, win_budgets


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--imputers", nargs="+", default=["graphflow"], choices=config.SWEEP_IMPUTERS)
    args = ap.parse_args()
    budgets = config.SWEEP_BUDGET_FRACTIONS
    slides, labels, group = load_ci_slides(log=log)
    GROUPING.update(clusters=group["clusters"], strata=group["strata"])
    log(f"=== multislide CI | tissues={config.CI_TISSUES} slides={labels} "
        f"imputers={args.imputers} budgets={budgets} ===")
    summary = [run_imputer(name, slides, labels, budgets) for name in args.imputers]
    log("\n===== CI HEADLINE (err_red vs BEST non-adaptive, CI excludes 0) =====")
    for name, wins in summary:
        log(f"  imputer={name:9s} closed-loop WIN budgets: {wins or 'NONE'}")
    log("Interpretation: NONE everywhere -> negative result holds with cross-slide evidence.\n"
        "Any budget listed -> a real (if small) closed-loop gain there; report it with its CI.")


if __name__ == "__main__":
    main()
