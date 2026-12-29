"""
Writes the stage-5 tables from the result files.  Run: python -u scripts/tables_stage5.py
"""
import os, sys, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES, GEN = ROOT / "results", ROOT / "paper" / "generated"
GEN.mkdir(parents=True, exist_ok=True)
J = lambda n: json.loads((RES / n).read_text(encoding="utf-8"))
pct = lambda b: f"{float(b) * 100:g}\\%"
NAME = {"kmeans": "$k$-means", "mi_greedy": "MI-greedy"}
BUD = ["0.005", "0.010", "0.020", "0.050", "0.100", "0.200"]


def num(x, d=3):
    return f"${x:+.{d}f}$".replace("+", "{+}") if round(x, d) != 0 else f"${0:.{d}f}$"


def ci(c, d=3):
    end = lambda x: f"{0:.{d}f}" if round(x, d) == 0 else f"{x:+.{d}f}"
    return f"$[{end(c[0])}, {end(c[1])}]$".replace("+", "{+}")


def pf(p):
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def write(name, lines):
    (GEN / name).write_text("\n".join(lines), encoding="utf-8"); print(f"[write] {GEN / name}")


S, C = J("stage5_summary.json"), J("stage5_control.json")
find = lambda fam, start, b: next(r for r in S[fam] if r["margin"].startswith(start) and r["budget"] == b)
d_ci = lambda r: f"{num(r['mean'])} {ci(r['ci95_boot'])}"

# main table: the 12 primary margins
rows = []
for b in BUD:
    r, g = find("primary", "residual - feasible", b), find("primary", "grid + local-variance - feasible", b)
    rows.append(f"{pct(b)} & {d_ci(r)} & {pf(r['p_holm'])} & {r['mde80_family']:.3f} & "
                f"{d_ci(g)} & {pf(g['p_holm'])} & {g['mde80_family']:.3f} \\\\")
write("stage5_main.tex", [r"\begin{tabular}{lcccccc}", r"\toprule",
      r" & \multicolumn{3}{c}{residual $-$ feasible} & \multicolumn{3}{c}{grid hybrid $-$ feasible} \\",
      r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
      r"Budget & $\Delta$ [95\% CI] & $p_H$ & MDE$_H$ & $\Delta$ [95\% CI] & $p_H$ & MDE$_H$ \\", r"\midrule",
      *rows, r"\bottomrule", r"\end{tabular}"])

# secondary family
out = [r"\begin{tabular}{llccc}", r"\toprule", r"Margin & Budget & $\Delta$ [95\% CI] & $p_H$ & MDE$_H$ \\"]
for title, keys in (("Location-aware imputer", ["grid + local-variance - grid (", "grid + local-variance - permuted", "residual - permuted",
                                                "reconstruction hybrid"]),
                    ("Graph imputer", ["grid + local-variance - feasible (PCC, GraphFlow)"])):
    out += [r"\midrule", rf"\multicolumn{{5}}{{l}}{{\emph{{{title}}}}} \\"]
    for k in keys:
        for b in BUD:
            r = find("secondary", k, b)
            lab = r["margin"].split(" (")[0].replace("grid + local-variance", "grid hybrid").replace("reconstruction hybrid", "50\\% hybrid")
            for a, n in NAME.items():
                lab = lab.replace(a, n)
            out.append(f"{lab.replace(' - ', ' $-$ ')} & {pct(b)} & {d_ci(r)} & {pf(r['p_holm'])} & {r['mde80_family']:.3f} \\\\")
write("stage5_secondary.tex", out + [r"\bottomrule", r"\end{tabular}"])

# synthetic control
cs = {(r["ell"], r["amp"], r["imputer"], r["margin"]): r for r in C["summary"]}
rows = []
for ell in sorted({r["ell"] for r in C["summary"]}):
    for amp in sorted({r["amp"] for r in C["summary"]}):
        if amp == 0 and ell != 1.0:
            continue                                  # without hidden variation the correlation length has no effect
        cells = []
        for imp, m in (("spatial_gp", "grid_lv - best fixed"), ("spatial_gp", "grid_lv - permuted"),
                       ("spatial_gp", "residual - best fixed"), ("graphflow", "grid_lv - best fixed")):
            r = cs[ell, amp, imp, m]
            cells.append(f"{num(r['mean'])} {ci(r['ci95'])}")
        rows.append(f"{'--' if amp == 0 else f'{ell:g}'} & {amp:g} & " + " & ".join(cells) + r" \\")
write("stage5_control.tex", [r"\begin{tabular}{llcccc}", r"\toprule",
      r" & & \multicolumn{3}{c}{location-aware imputer} & graph imputer \\", r"\cmidrule(lr){3-5}\cmidrule(lr){6-6}",
      r"Length & $a_{\mathrm{hid}}$ & grid hybrid $-$ best fixed & grid hybrid $-$ permuted & residual $-$ best fixed & "
      r"grid hybrid $-$ best fixed \\", r"\midrule", *rows, r"\bottomrule", r"\end{tabular}"])

# control on the real slides
rows = []
for a in ("2", "4", "8"):
    p = find("control", "control", a)
    d = lambda k: find("descriptive", k, a)
    rows.append(f"{a} & {S['injected_in_top50'][a]:.1f} & {d_ci(p)} & {pf(p['p_holm'])} & "
                f"{d_ci(d('control: grid + local-variance - permuted'))} & {d_ci(d('control: residual - feasible'))} & "
                f"{d_ci(d('control: grid + local-variance - grid (PCC, GraphFlow)'))} \\\\")
write("stage5_injected.tex", [r"\begin{tabular}{lcccccc}", r"\toprule",
      r" & & \multicolumn{4}{c}{location-aware imputer} & graph imputer \\", r"\cmidrule(lr){3-6}\cmidrule(lr){7-7}",
      r"$a_{\mathrm{inj}}$ & in top 50 & grid hybrid $-$ grid & $p_H$ & grid hybrid $-$ permuted & residual $-$ feasible & "
      r"grid hybrid $-$ grid \\", r"\midrule", *rows, r"\bottomrule", r"\end{tabular}"])

# mean accuracy of fixed designs and policies under both imputers
rows = []
for b in BUD:
    r, m = find("descriptive", "feasible: location-aware - GraphFlow", b), S["mean_pcc"][b]
    w = S["imputer_weights"][b]
    rows.append(f"{pct(b)} & " + " & ".join(f"{m['graphflow'][p]:.3f} & {m['spatial_gp'][p]:.3f}"
                for p in ("grid", "kmeans", "mi_greedy", "residual", "grid_lv")) + f" & {d_ci(r)} & {w['space_share']:.2f} \\\\")
write("stage5_abs.tex", [r"\begin{tabular}{l*{10}{c}cc}", r"\toprule",
      r" & \multicolumn{2}{c}{grid} & \multicolumn{2}{c}{$k$-means} & \multicolumn{2}{c}{MI-greedy} & \multicolumn{2}{c}{residual}"
      r" & \multicolumn{2}{c}{grid hybrid} & feasible: & spatial \\",
      r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}\cmidrule(lr){10-11}",
      "Budget" + " & graph & loc." * 5 + r" & loc. $-$ graph [95\% CI] & share \\", r"\midrule", *rows, r"\bottomrule", r"\end{tabular}"])

g = list(S["graph"].values())
facts = {k: {"mean": float(np.mean([x[k] for x in g])), "min": min(x[k] for x in g), "max": max(x[k] for x in g)} for k in g[0]}
(GEN / "facts_stage5.json").write_text(json.dumps(facts, indent=1), encoding="utf-8")
print("[write]", GEN / "facts_stage5.json")
