"""
Figures 4 and 5: the reconstruction and detection results across budgets, read from the registered summaries (stages 2
to 5) and the post hoc checks. Writes paper/fig_reconstruction.pdf and paper/fig_detection.pdf.
Run: python -u scripts/figure_results.py
"""
import os, sys, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src")); sys.path.insert(0, os.path.dirname(__file__))
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
from stare.plotting import paper_style
paper_style()
import matplotlib.pyplot as plt
import matplotlib.ticker
from stage4_analysis import feasible, POOL, BUD, DET

ROOT = Path(__file__).resolve().parents[1]
J = lambda n: json.loads((ROOT / "results" / n).read_text(encoding="utf-8"))
BLUE, ORANGE, GREEN, GREY, INK = "#2a78d6", "#eb6834", "#1baf7a", "#6b6b6b", "#222222"
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#888888",
                     "axes.linewidth": 0.6, "xtick.color": "#555555", "ytick.color": "#555555", "axes.labelcolor": INK,
                     "legend.frameon": False, "lines.linewidth": 1.5})


def rows(rs, start):
    """budget (%), mean, CI of the registered margins whose name starts with `start`, in budget order."""
    out = [(float(r["budget"]) * 100, r["mean"], r.get("ci95_boot") or r.get("ci95_unadjusted")) for r in rs if r["margin"].startswith(start)]
    return sorted(out)


def margins(ax, pts, color, label, marker, off=1.0, **kw):
    x = np.array([p[0] for p in pts]) * off; m = np.array([p[1] for p in pts]); c = np.array([p[2] for p in pts])
    ax.errorbar(x, m, yerr=[m - c[:, 0], c[:, 1] - m], color=color, marker=marker, ms=4.2, capsize=1.8, elinewidth=0.9, label=label, **kw)


def finish(ax, budgets, title, ylabel, loc, zero=True, **kw):
    if zero:
        ax.axhline(0, color=GREY, lw=0.8, ls="--", zorder=0)
    ax.set_xscale("log"); ax.set_xticks(budgets); ax.set_xticklabels([f"{b:g}" for b in budgets])
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_xlabel("budget (% of regions)"); ax.set_ylabel(ylabel); ax.set_title(title, loc="left", fontsize=8.3)
    ax.legend(fontsize=6.4, loc=loc, handlelength=1.8, **kw)


def save(fig, name):
    fig.savefig(ROOT / "paper" / f"{name}.pdf"); fig.savefig(ROOT / "figures" / f"{name}.png", dpi=200); print(f"[write] {name}")


S2, S3, S4, S5, PH = (J(f"{n}.json") for n in ("stage2_summary", "stage3_summary", "stage4_summary", "stage5_summary", "stage4_posthoc"))
R2, R4, R5 = J("stage2_runs.json"), J("stage4_runs.json"), J("stage5_runs.json")
L, CL = R5["slides"], list(R5["grouping"]["clusters"])
assert R2["slides"] == L and R4["slides"] == L
ALL6, ALL4 = [float(b) * 100 for b in BUD], [float(b) * 100 for b in DET]

fig, ax = plt.subplots(1, 3, figsize=(7.0, 2.55), constrained_layout=True)
v = lambda b, p, imp: np.array([R5["E"][l][b][p][imp]["pcc"] for l in L])
for imp, color, name in (("graphflow", BLUE, "graph"), ("spatial_gp", ORANGE, "location-aware")):
    ax[0].plot(ALL6, [feasible({p: v(b, p, imp) for p in POOL}, CL).mean() for b in BUD], "-o", color=color, ms=4, label=f"feasible design, {name}")
    ax[0].plot(ALL6, [v(b, "residual", imp).mean() for b in BUD], "--s", color=color, ms=4, mfc="white", label=f"residual policy, {name}")
finish(ax[0], ALL6, "(a) Accuracy", "correlation with truth", "lower right", zero=False)
margins(ax[1], rows(S2["primary"], "RQ1 residual"), GREY, "graph, all unmeasured regions", "D", 0.94)
margins(ax[1], rows(S4["E"]["primary"], "residual - feasible"), BLUE, "graph, common test regions", "o")
margins(ax[1], rows(S5["primary"], "residual - feasible"), ORANGE, "location-aware", "s", 1.06)
finish(ax[1], ALL6, "(b) Residual $-$ feasible design", "difference in correlation", "lower right")
margins(ax[2], rows(S3["primary"], "hybrid rec f=0.5"), BLUE, "50% hybrid, graph", "o", 0.94)
margins(ax[2], rows(S3["primary"], "hybrid rec f=0.8"), GREY, "80% hybrid, graph", "D")
margins(ax[2], rows(S5["primary"], "grid + local-variance - feasible"), ORANGE, "grid hybrid, location-aware", "s", 1.06)
finish(ax[2], ALL6, "(c) Hybrids $-$ fixed design", "difference in correlation", "lower right")
ax[0].set_ylim(0.18, 0.8); ax[1].set_ylim(-0.20, 0.03); ax[2].set_ylim(-0.20, 0.03)
save(fig, "fig_reconstruction")

tuned = {}
cl = np.asarray(CL, dtype=object)
for b in DET:
    vals = {c: np.array([R4["P"][l][b][c]["recall"] for l in L]) for c in sorted(R4["P"][L[0]][b])}
    t = np.zeros(len(L))
    for s in sorted(set(CL), key=str):
        h = cl == s; t[h] = vals[max(vals, key=lambda c: vals[c][~h].mean())][h]
    tuned[b] = t
c2 = lambda b, p: np.array([R2["A"][l][b][p]["recall"] for l in L])
fe = {b: feasible({p: c2(b, p) for p in POOL}, CL) for b in DET}
for b, r in zip(DET, S4["P"]["primary"]):
    assert r["budget"] == b and np.isclose((tuned[b] - fe[b]).mean(), r["mean"])
fig, ax = plt.subplots(1, 3, figsize=(7.0, 2.55), constrained_layout=True)
ax[0].plot(ALL4, [b / 100 for b in ALL4], ":", color=INK, lw=1.1, label="random (expected)")
ax[0].plot(ALL4, [fe[b].mean() for b in DET], "-D", color=GREY, ms=4, label="feasible design")
ax[0].plot(ALL4, [c2(b, "diversity").mean() for b in DET], "-^", color=GREEN, ms=4, label="diversity sampler (fixed)")
ax[0].plot(ALL4, [c2(b, "local_variance").mean() for b in DET], "--o", color=BLUE, ms=4, mfc="white", label="local-variance, registered")
ax[0].plot(ALL4, [tuned[b].mean() for b in DET], "-s", color=ORANGE, ms=4, label="local-variance, tuned")
finish(ax[0], ALL4, "(a) Share of targets found", "recall", "upper left", zero=False)
margins(ax[1], rows(S2["primary"], "RQ2 local_variance - local_variance_perm"), BLUE, "registered $-$ permuted values", "o", 0.97)
margins(ax[1], rows(PH["tuned_minus_constant"], "tuned"), ORANGE, "tuned $-$ constant values", "s", 1.03)
finish(ax[1], ALL4, "(b) What the values add", "difference in recall", "upper left")
margins(ax[2], rows(S2["primary"], "RQ2 local_variance - feasible"), BLUE, "registered $-$ feasible design", "o", 0.95)
margins(ax[2], rows(S4["P"]["primary"], "tuned"), ORANGE, "tuned $-$ feasible design", "s")
margins(ax[2], rows(PH["tuned_minus_diversity"], "tuned"), GREEN, "tuned $-$ diversity sampler", "^", 1.05)
finish(ax[2], ALL4, "(c) Against fixed designs", "difference in recall", "upper left")
ax[1].set_ylim(-0.04, 0.21); ax[2].set_ylim(-0.04, 0.21)
save(fig, "fig_detection")
print("tuned recall:", {b: round(float(t.mean()), 3) for b, t in tuned.items()})
