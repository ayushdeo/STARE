"""
Figure 1b: where a fixed design, the local-variance feedback policy, and the same policy given permuted values
place a 10% budget on a synthetic slide from the detection positive control (control_synthetic_detection.py,
ROI amplitude 8). The slide shown is the one of the control's 8 whose feedback-minus-permuted recall margin is
closest to the mean margin, so it is typical rather than the best case. Uses the package's simulator, imputer,
policies and feedback ablation; writes paper/fig_overview_maps.pdf. Panel (a) is drawn in TikZ in the manuscript.
"""
import os, sys
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, HERE)
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
from stare.plotting import paper_style
paper_style()
import matplotlib.pyplot as plt

from stare import config
from stare.imputer import build_imputer
from stare.policies import build_policy
from stare.policies.feedback import FeedbackAblation
from control_synthetic_detection import make_slide, selected_set, recall, R_SIDE, IMPUTER, N_SLIDES

ALPHA = 8.0
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper" / "fig_overview_maps.pdf"
PNG = ROOT / "figures" / "fig_overview_maps.png"
ARMS = [("Fixed design ($k$-means)", lambda: build_policy("kmeans")),
        ("Feedback policy (local-variance)", lambda: build_policy("local_variance", beta=0.5)),
        ("Same policy, permuted values",
         lambda: FeedbackAblation(build_policy("local_variance", beta=0.5), "permute"))]


def main():
    imputer = build_imputer(IMPUTER)
    runs = []
    for s in range(N_SLIDES):
        slide, roi = make_slide(ALPHA, 3000 + s)
        sels = [selected_set(slide, imputer, make()) for _, make in ARMS]
        runs.append((slide, roi, sels, [recall(x, roi) for x in sels]))
    margin = np.array([r[3][1] - r[3][2] for r in runs])
    pick = int(np.argmin(np.abs(margin - margin.mean())))
    print(f"feedback - permuted recall: mean {margin.mean():+.3f}; showing seed {3000 + pick} ({margin[pick]:+.3f})")
    slide, roi, sels, recs = runs[pick]

    gx = (slide.region_coords[:, 0] / config.REGION_UM).astype(int)
    gy = (slide.region_coords[:, 1] / config.REGION_UM).astype(int)
    roi_img = np.where(roi.reshape(R_SIDE, R_SIDE), 1.0, np.nan)
    fig, axes = plt.subplots(1, 3, figsize=(6.2, 1.5))
    for ax, (title, _), sel, rc in zip(axes, ARMS, sels, recs):
        ax.scatter(gx, gy, s=0.5, color="0.72", lw=0, zorder=1)
        ax.imshow(roi_img, cmap="Reds", vmin=0, vmax=7, origin="lower", interpolation="nearest", zorder=0)
        ax.contour(roi.reshape(R_SIDE, R_SIDE).astype(float), levels=[0.5], colors="#c44e52", linewidths=0.8)
        sc = ax.scatter(gx[sel], gy[sel], c=np.arange(len(sel)), cmap="viridis", s=6,
                        edgecolors="white", linewidths=0.4, zorder=3)
        ax.set_title(title, fontsize=7.5, pad=2)
        ax.set_xlabel(f"ROI recall {rc:.2f}", fontsize=7.5, labelpad=1)
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_xlim(-0.5, R_SIDE - 0.5); ax.set_ylim(-0.5, R_SIDE - 0.5)
        for sp in ax.spines.values():
            sp.set_linewidth(0.5)
        print(f"{title}: recall={rc:.3f}  n={len(sel)}")
    cb = fig.colorbar(sc, ax=axes, fraction=0.022, pad=0.015)
    cb.set_ticks([0, len(sels[0]) - 1]); cb.set_ticklabels(["first", "last"])
    cb.ax.tick_params(labelsize=6.5, length=0); cb.outline.set_linewidth(0.5)
    for p in (OUT, PNG):
        p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(p, dpi=200, bbox_inches="tight", pad_inches=0.01)
        print(f"[write] {p}")


if __name__ == "__main__":
    main()
