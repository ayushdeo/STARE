"""
Stage-5 registered analysis (registered_plans/stage5.md): reconstruction margins under the location-aware imputer, the
same margins under GraphFlow, the injected-variation control, and imputer diagnostics; writes
results/stage5_summary.json.  Run: python -u scripts/stage5_analysis.py
"""
import os, sys, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))
from pathlib import Path
import numpy as np

from stare import config
from stage4_analysis import summarize, feasible, POOL, BUD

RES = Path(config.RESULTS_ROOT)
GP, FLOW = "spatial_gp", "graphflow"


def analyse(D):
    L, CL = D["slides"], list(D["grouping"]["clusters"])
    missing = [l for l in L if any(b not in D["E"].get(l, {}) for b in BUD) or len(D.get("C", {}).get(l, {})) < len(D["control"]["alphas"])]
    if missing:
        raise SystemExit(f"stage 5 is incomplete for {len(missing)} slides: {missing}")
    v = lambda b, p, imp, m="pcc": np.array([D["E"][l][b][p][imp][m] for l in L], float)
    fe = lambda b, imp: feasible({p: v(b, p, imp) for p in POOL}, CL)
    prim, sec, desc = [], [], []
    for b in BUD:
        f = fe(b, GP)
        prim.append(("residual - feasible (PCC, location-aware)", b, v(b, "residual", GP) - f))
        prim.append(("grid + local-variance - feasible (PCC, location-aware)", b, v(b, "grid_lv", GP) - f))
        sec.append(("grid + local-variance - grid (PCC, location-aware)", b, v(b, "grid_lv", GP) - v(b, "grid", GP)))
        sec.append(("grid + local-variance - permuted (PCC, location-aware)", b, v(b, "grid_lv", GP) - v(b, "grid_lv_perm", GP)))
        sec.append(("residual - permuted (PCC, location-aware)", b, v(b, "residual", GP) - v(b, "residual_perm", GP)))
        rule = D["rec_rule"][b]
        sec.append((f"reconstruction hybrid - {rule} (PCC, location-aware)", b, v(b, "hyb_rec", GP) - v(b, rule, GP)))
        g = fe(b, FLOW)
        sec.append(("grid + local-variance - feasible (PCC, GraphFlow)", b, v(b, "grid_lv", FLOW) - g))
        desc.append(("feasible: location-aware - GraphFlow (PCC)", b, f - g))
        desc.append(("residual - feasible (PCC, GraphFlow)", b, v(b, "residual", FLOW) - g))
        desc.append(("grid + local-variance - feasible: change with imputer (PCC)", b,
                     v(b, "grid_lv", GP) - f - (v(b, "grid_lv", FLOW) - g)))
        fm = -feasible({p: -v(b, p, GP, "mse") for p in POOL}, CL)
        desc.append(("feasible - grid + local-variance (MSE, location-aware)", b, fm - v(b, "grid_lv", GP, "mse")))
    ctrl, cdesc = [], []
    for a in (f"{x:g}" for x in D["control"]["alphas"]):
        c = lambda p, imp, m="pcc": np.array([D["C"][l][a][p][imp].get(m, np.nan) for l in L], float)
        ctrl.append(("control: grid + local-variance - grid (PCC, location-aware)", a, c("grid_lv", GP) - c("grid", GP)))
        cdesc.append(("control: grid + local-variance - grid (PCC, GraphFlow)", a, c("grid_lv", FLOW) - c("grid", FLOW)))
        cdesc.append(("control: grid + local-variance - permuted (PCC, location-aware)", a, c("grid_lv", GP) - c("grid_lv_perm", GP)))
        cdesc.append(("control: residual - feasible (PCC, location-aware)", a,
                      c("residual", GP) - feasible({p: c(p, GP) for p in POOL}, CL)))
    means = {b: {imp: {p: float(v(b, p, imp).mean()) for p in D["E"][L[0]][b]} for imp in (FLOW, GP)} for b in BUD}
    weights = {b: {k: float(np.mean([D["E"][l][b]["grid"][GP].get(k, np.nan) for l in L])) for k in ("space_share", "noise_share")}
               for b in BUD}
    return {"status": "registered stage-5 analysis (registered_plans/stage5.md)",
            "primary": summarize(prim, CL, "stage 5 primary"), "secondary": summarize(sec, CL, "stage 5 secondary"),
            "control": summarize(ctrl, CL, "stage 5 control"),
            "descriptive": summarize(desc + cdesc, CL, "stage 5 descriptive"),
            "injected_in_top50": {a: float(np.mean([D["C"][l][a]["_injected_in_top50"] for l in L])) for a in D["C"][L[0]]},
            "mean_pcc": means, "imputer_weights": weights, "graph": D["G"], "gate": D.get("gate", {})}


def main():
    s = analyse(json.loads((RES / "stage5_runs.json").read_text(encoding="utf-8")))
    (RES / "stage5_summary.json").write_text(json.dumps(s, indent=1), encoding="utf-8")
    for fam in ("primary", "secondary", "control", "descriptive"):
        for r in s[fam]:
            print(f"{fam[:4]} {r['margin'][:62]:62s} {r['budget']:>5} {r['mean']:+.4f} {np.round(r['ci95_boot'], 4)} "
                  f"pH={r['p_holm']:.3f} MDE={r['mde80_family']}")
    e = [g["edges_within_2_pitches"] for g in s["graph"].values()]
    print(f"graph edges within 2 pitches: mean {np.mean(e):.2f}, range {min(e):.2f} to {max(e):.2f}")


if __name__ == "__main__":
    main()
