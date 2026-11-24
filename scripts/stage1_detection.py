"""
Stage 1: local-variance policy against coverage designs for reconstruction and ROI detection; writes
results/stage1_detection.json.  Run: python -u scripts/stage1_detection.py
"""
import os, sys, json, pickle
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass
from pathlib import Path
import numpy as np

from stare import config, metrics, stats
from stare.simulator import AcquisitionSimulator
from stare.imputer import build_imputer
from stare.slides import load_ci_slides
from stare.policies import build_policy

IMPUTER = "graphflow"
BUDGETS = [0.02, 0.05, 0.10, 0.20]
ROI_QUANTILE = 0.80
COVERAGE = ["kmeans", "grid", "mi_greedy"]
BOOT = 5000


def log(m): print(m, flush=True)


GROUPING = {}


def roi_mask(slide):
    het = metrics.local_heterogeneity(slide.expression, slide.region_coords, slide.hvg_idx)
    return het >= np.quantile(het, ROI_QUANTILE), het


def profiled_and_score(slide, imputer, policy_or_order, bf):
    sim = AcquisitionSimulator(slide, imputer, bf)
    st = sim.reset()
    if isinstance(policy_or_order, (list, np.ndarray)):
        for i in policy_or_order:
            if sim.done:
                break
            if not st.mask[int(i)]:
                st = sim.reveal(int(i))
    else:
        while not sim.done:
            st = sim.reveal(policy_or_order.select(st))
    return np.array(sim.profiled, dtype=int), sim.score()["pcc_top50"]


def main():
    imputer = build_imputer(IMPUTER)
    slides, labels, group = load_ci_slides(log=log)
    GROUPING.update(clusters=group["clusters"], strata=group["strata"])
    log(f"=== real-data detection | slides={labels} imputer={IMPUTER} budgets={BUDGETS} ===")

    POLICIES = COVERAGE + ["local_variance"]
    rows = {}
    for bf in BUDGETS:
        rec_pcc = {p: [] for p in POLICIES + ["oracle"]}
        rec_det = {p: [] for p in POLICIES + ["oracle"]}
        for si, slide in enumerate(slides):
            roi, het = roi_mask(slide)
            oracle_order = list(np.argsort(-het))
            for p in POLICIES:
                pk = {"imputer": imputer} if p == "error_reduction" else ({"beta": 0.5} if p == "local_variance" else {})
                prof, pcc = profiled_and_score(slide, imputer, build_policy(p, **pk), bf)
                rec_pcc[p].append(pcc); rec_det[p].append(metrics.detection_recall(prof, roi))
            prof, pcc = profiled_and_score(slide, imputer, oracle_order, bf)
            rec_pcc["oracle"].append(pcc); rec_det["oracle"].append(metrics.detection_recall(prof, roi))
            log(f"  [{bf:.2f}] slide {si+1}/{len(slides)} {labels[si]} done")
        best_cov_pcc = np.maximum.reduce([rec_pcc[p] for p in COVERAGE])
        best_cov_det = np.maximum.reduce([rec_det[p] for p in COVERAGE])
        m_recon = stats.paired_margin_summary(np.array(rec_pcc["local_variance"]), best_cov_pcc, BOOT, config.CI_ALPHA, config.CI_SEED, **GROUPING)
        m_detect = stats.paired_margin_summary(np.array(rec_det["local_variance"]), best_cov_det, BOOT, config.CI_ALPHA, config.CI_SEED, **GROUPING)
        rows[f"{bf:.2f}"] = {
            "reconstruction_pcc_means": {p: float(np.mean(v)) for p, v in rec_pcc.items()},
            "detection_recall_means": {p: float(np.mean(v)) for p, v in rec_det.items()},
            "local_variance_recon_vs_bestcover": m_recon,
            "local_variance_detect_vs_bestcover": m_detect,
        }
        log(f"  == budget {bf:.2f}: RECON value-cover={m_recon['mean']:+.3f} CI={m_recon['ci95']} "
            f"excl0={m_recon['ci_excludes_zero']} | DETECT value-cover={m_detect['mean']:+.3f} "
            f"CI={m_detect['ci95']} excl0={m_detect['ci_excludes_zero']} "
            f"(oracle_recall={np.mean(rec_det['oracle']):.3f} cover_recall={best_cov_det.mean():.3f})")

    out = Path(config.RESULTS_ROOT) / "stage1_detection.json"
    out.write_text(json.dumps({"imputer": IMPUTER, "slides": labels, "grouping": GROUPING, "region_mode": config.REGION_MODE, "budgets": BUDGETS,
                               "roi_quantile": ROI_QUANTILE, "rows": rows}, indent=2), encoding="utf-8")
    log(f"[write] {out}")
    log("\nExpected: reconstruction margin <= 0 (adaptivity no help) AND detection margin > 0 at useful "
        "budgets (adaptivity helps) -> the split holds on real data.")


if __name__ == "__main__":
    main()
