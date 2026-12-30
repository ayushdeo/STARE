"""
Figure 2: how each feedback policy turns its measurements into the next region to measure. One real step of the
local-variance policy and one of the residual policy, halfway through a 10% budget, on the synthetic slide of Figure 1b.
Every map is computed by the package; the policy's own select() must pick the region the figure marks.
Writes paper/fig_policy_step.pdf.  Run: python -u scripts/figure_policy_step.py
"""
import os, sys
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src")); sys.path.insert(0, HERE)
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
from stare.plotting import paper_style
paper_style()
import matplotlib.pyplot as plt
from sklearn.neighbors import NearestNeighbors

from stare.imputer import build_imputer
from stare.policies import build_policy
from stare.simulator import AcquisitionSimulator
from control_synthetic_detection import make_slide, R_SIDE, G, N_HOTSPOT_GENES, BUDGET

SEED, AMPLITUDE = 3005, 8.0          # the slide of Figure 1b (chosen there by rule)
ROOT = Path(__file__).resolve().parents[1]
OUT, PNG = ROOT / "paper" / "fig_policy_step.pdf", ROOT / "figures" / "fig_policy_step.png"
INK, RED = "#222222", "#c44e52"


def halfway(slide, pol, imp):
    sim = AcquisitionSimulator(slide, imp, BUDGET); st = sim.reset()
    while len(st.profiled) < sim.budget // 2:
        st = sim.reveal(pol.select(st))
    return st


def main():
    slide, roi = make_slide(AMPLITUDE, SEED)
    imp, N = build_imputer("graphflow"), slide.n_regions

    lv = build_policy("local_variance", beta=0.5); s1 = halfway(slide, lv, imp); U1 = s1.unprofiled
    acc = lv._accumulate(s1); S0 = acc["S0"][U1][:, None]
    v = (acc["S2"][U1] / S0 - (acc["S1"][U1] / S0) ** 2).mean(1); d = np.sqrt(acc["mind2"][U1])
    a1 = (v - v.mean()) / v.std() + 0.5 * (d - d.mean()) / d.std(); n1 = int(U1[a1.argmax()])
    assert n1 == lv.select(s1)

    rs = build_policy("residual", imputer=imp); s2 = halfway(slide, rs, imp); U2 = s2.unprofiled
    r, u = rs._loo_residuals(s2), imp._influence_uncertainty(s2)
    F = imp.features(slide)
    near = NearestNeighbors(n_neighbors=10).fit(F[s2.profiled]).kneighbors(F[U2])[1]
    e = r[near].mean(1); a2 = rs._error_reduction_scores(s2, U2); n2 = int(U2[a2.argmax()])
    assert np.allclose(e * u, rs._unit_error(s2)) and n2 == rs.select(s2)

    hidden = np.arange(G - N_HOTSPOT_GENES, G); gene = hidden[slide.expression[:, hidden].var(0).argmax()]
    rows = [(s1, U1, slide.expression[s1.profiled, gene], [v, d, a1], n1,
             ["Measured expression\n(one gene shown)", "Local variance\n$z(v_i)$", "Distance to measured\nregions, $0.5\\,z(d_i)$", "Score $a_i$\nand next region"],
             [r"$\rightarrow$", r"$+$", r"$=$"]),
            (s2, U2, r, [e, u, a2], n2,
             ["Prediction error $r_j$\nat measured regions", "Mean $r_j$ of the most\nsimilar measured regions", "Graph uncertainty\n$u_i$", "Score $a_i$ (summed)\nand next region"],
             [r"$\rightarrow$", r"$\times$", r"$\rightarrow$"])]
    fig, axes = plt.subplots(2, 4, figsize=(6.5, 3.3), gridspec_kw={"wspace": 0.20, "hspace": 0.30})
    for row, (st, U, meas, maps, nxt, titles, ops) in enumerate(rows):
        x, y = np.arange(N) % R_SIDE, np.arange(N) // R_SIDE
        for col, ax in enumerate(axes[row]):
            ax.contour(roi.reshape(R_SIDE, R_SIDE).astype(float), levels=[0.5], colors=RED, linewidths=0.7, zorder=2)
            if col == 0:
                ax.scatter(x, y, s=0.6, color="0.75", lw=0, zorder=1)
                ax.scatter(x[st.profiled], y[st.profiled], c=meas, cmap="Blues", s=17, edgecolors=INK, linewidths=0.5,
                           vmin=meas.min() - 0.15 * np.ptp(meas), zorder=3)
            else:
                m = np.full(N, np.nan); m[U] = maps[col - 1]
                ax.imshow(m.reshape(R_SIDE, R_SIDE), cmap="Blues", origin="lower", interpolation="nearest", zorder=0)
                ax.scatter(x[st.profiled], y[st.profiled], s=5, color=INK, lw=0, zorder=3)
            if col == 3:
                ax.scatter(x[nxt], y[nxt], marker="*", s=95, color="#eb6834", edgecolors="white", linewidths=0.7, zorder=4)
            ax.set_title(titles[col], fontsize=7.5, pad=3, color=INK)
            ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([]); ax.set_xlim(-0.5, R_SIDE - 0.5); ax.set_ylim(-0.5, R_SIDE - 0.5)
            for sp in ax.spines.values():
                sp.set_linewidth(0.5)
            if col:
                ax.text(-0.1, 0.5, ops[col - 1], transform=ax.transAxes, ha="center", va="center", fontsize=10)
        axes[row, 0].text(-0.13, 0.5, ["Local-variance policy\n(find variable tissue)", "Residual policy\n(improve reconstruction)"][row],
                          transform=axes[row, 0].transAxes, rotation=90, ha="center", va="center", fontsize=7.5, color=INK)
    for p in (OUT, PNG):
        fig.savefig(p, dpi=200, bbox_inches="tight", pad_inches=0.02); print(f"[write] {p}")
    print(f"next region: local-variance {n1} (inside a heterogeneous region: {bool(roi[n1])}), residual {n2} ({bool(roi[n2])})")


if __name__ == "__main__":
    main()
