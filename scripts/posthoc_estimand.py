"""
Post hoc estimand sensitivity (not registered). The registered tests sum each margin within a study, so the
quantity they target is the slide-weighted mean: a study with four slides counts four times as much as a study
with one. This script re-reads every registered primary margin and recomputes it with each study weighted
equally (the mean of within-study means), with a bootstrap over study means and an exact sign-flip test over
study means, Holm-adjusted within the same family. It reports where, if anywhere, a registered conclusion
would change. Runs from the committed results in seconds; writes results/posthoc_estimand.json.
Run: python scripts/posthoc_estimand.py
"""
import os, sys, json, io, contextlib, importlib.util
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from pathlib import Path
import numpy as np
from stare import config, stats

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "posthoc_estimand.json"

_calls, _written = [], {}
_signflip = stats.signflip_p


def _recording_signflip(x, clusters=None, *a, **k):
    p = _signflip(x, clusters, *a, **k)
    _calls.append((np.asarray(x, float).copy(), None if clusters is None else list(clusters), float(p)))
    return p


def _capture(self, data, *a, **k):
    _written[Path(self).name] = data
    return len(data)


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    # power summaries and inversion intervals are not needed here
    shared = [m for m in (mod, sys.modules.get("stage4_analysis")) if m is not None]    # stage 5 imports stage 4's
    for m in shared:
        if hasattr(m, "mde80"):
            m.mde80 = lambda *a, **k: None
        if hasattr(m, "signflip_interval"):
            m.signflip_interval = lambda *a, **k: [None, None]
    return mod


def run_registered(name, out_file):
    """Run a registered analysis with file writes captured in memory; return its summary and the tests it ran."""
    _calls.clear()
    mod = _load(name)
    real = Path.write_text
    stats.signflip_p, Path.write_text = _recording_signflip, _capture
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            mod.main()
    finally:
        stats.signflip_p, Path.write_text = _signflip, real
    return json.loads(_written[out_file]), list(_calls)


def match(row, calls, used):
    """The recorded test behind a summary row: same p-value and same mean."""
    hits = [i for i, (x, _, p) in enumerate(calls)
            if i not in used and p == row["p"] and abs(x.mean() - row["mean"]) < 6e-5]
    if not hits:
        raise RuntimeError(f"no recorded test for {row.get('margin')} {row.get('budget')}")
    used.add(hits[0])
    return calls[hits[0]]


def equal_study(x, cl, B=config.CI_BOOTSTRAP, seed=config.CI_SEED):
    cl = np.asarray(cl, dtype=object)
    keys = sorted(set(cl.tolist()), key=str)
    m = np.array([x[cl == k].mean() for k in keys])
    rng = np.random.default_rng(seed)
    boots = m[rng.integers(0, len(m), size=(B, len(m)))].mean(1)
    lo, hi = np.percentile(boots, [100 * config.CI_ALPHA / 2, 100 * (1 - config.CI_ALPHA / 2)])
    return {"mean": float(m.mean()), "ci95": [float(lo), float(hi)], "p": float(_signflip(m, list(range(len(m)))))}


def families():
    out = []
    s1, calls = run_registered("stage1_analysis", "stage1_summary.json")
    rows = [dict(r, p=r["signflip_p"]) for r in s1["rows"] if r.get("primary")]
    out.append(("stage 1 primary", rows, calls, "holm_p_primary"))
    for name, file in (("stage2_analysis", "stage2_summary.json"), ("stage3_analysis", "stage3_summary.json")):
        s, calls = run_registered(name, file)
        out.append((f"stage {name[5]} primary", s["primary"], calls, "p_holm"))
    s4, calls = run_registered("stage4_analysis", "stage4_summary.json")
    for part in ("E", "T", "P"):
        if isinstance(s4.get(part), dict) and "primary" in s4[part]:
            out.append((f"stage 4 {part} primary", s4[part]["primary"], calls, "p_holm"))
    s5, calls = run_registered("stage5_analysis", "stage5_summary.json")
    out.append(("stage 5 primary", s5["primary"], calls, "p_holm"))
    return out


def main():
    result, changes = {"status": "post hoc (not registered): equal-study-weight sensitivity of every registered "
                                 "primary margin", "families": []}, []
    for fam, rows, calls, holm_key in families():
        used, recs = set(), []
        for r in rows:
            x, cl, _ = match(r, calls, used)
            e = equal_study(x, cl)
            recs.append({"margin": r["margin"], "budget": r.get("budget", ""), "n_studies": len(set(cl)),
                         "slide_weighted": {"mean": float(x.mean()), "p": r["p"], "p_holm": r[holm_key]},
                         "equal_study": e})
        for rec, h in zip(recs, stats.holm([r["equal_study"]["p"] for r in recs])):
            rec["equal_study"]["p_holm"] = h
            sw, es = rec["slide_weighted"], rec["equal_study"]
            rec["sign_changed"] = bool(np.sign(sw["mean"]) != np.sign(es["mean"]))
            rec["holm_decision_changed"] = bool((sw["p_holm"] < 0.05) != (h < 0.05))
            if rec["sign_changed"] or rec["holm_decision_changed"]:
                changes.append(f"{fam}: {rec['margin']} {rec['budget']}")
        result["families"].append({"family": fam, "margins": recs})
    result["changed"] = changes
    OUT.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(f"[write] {OUT}")
    for f in result["families"]:
        print(f"== {f['family']} ({len(f['margins'])})")
        for r in f["margins"]:
            sw, es = r["slide_weighted"], r["equal_study"]
            flag = " <-- changed" if r["sign_changed"] or r["holm_decision_changed"] else ""
            print(f"  {r['margin'][:50]:50s} {str(r['budget']):>6} slide {sw['mean']:+.4f} pH={sw['p_holm']:.3f} | "
                  f"study {es['mean']:+.4f} [{es['ci95'][0]:+.4f},{es['ci95'][1]:+.4f}] pH={es['p_holm']:.3f}{flag}")
    print("changed:", changes or "none")


if __name__ == "__main__":
    main()
