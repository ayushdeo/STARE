"""
Build the anonymized supplementary archive submitted with the paper: paper/tmlr_supplementary.zip.

The archive is this repository's code, result files, registered plans, and SOFisher run logs, with the author's
name and the commit identifiers removed. It is written only if every check passes:
  * every Python file compiles and every policy runs on a synthetic slide;
  * no identifying string and no commit identifier remains;
  * the registered analyses, rerun from the extracted archive, reproduce the committed summaries;
  * every table, regenerated from the extracted archive, is byte-identical to paper/generated/.

Run from the repository root:  python tools/build_supplement.py
"""
import io, json, re, subprocess, sys, tempfile, zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper" / "tmlr_supplementary.zip"
TOP = "supplementary/"
INCLUDE = ["src/stare/**/*.py", "scripts/*.py", "tests/test_equations.py", "results/**/*.json", "registered_plans/stage*.md",
           "sofisher_native_run/*", "sofisher_resume_patch/*.py", "figures/sofisher_native_curve.pdf",
           "pyproject.toml", "requirements.txt"]
FORBIDDEN = [r"ayush", r"\bdeo\b", r"abhijeet", r"southern california", r"\busc\b", r"laptop-", r"github\.com/",
             r"gmail", r"aadeo"]
HASH = re.compile(r"(?<![0-9A-Za-z])(?=[0-9a-f]*[a-f])(?=[0-9a-f]*[0-9])[0-9a-f]{7,40}(?![0-9A-Za-z])")
ANALYSES = ["stage1_analysis.py", "stage2_analysis.py", "stage2_comparator_inference.py", "stage3_analysis.py",
            "stage4_analysis.py", "stage5_analysis.py"]
TABLES = ["tables_stage1.py", "tables_stage2.py", "tables_stage3.py", "tables_stage4.py", "tables_stage5.py", "posthoc_robustness.py",
          "posthoc_estimand.py", "posthoc_stage4.py", "claims_ledger.py", "figure_overview.py", "figure_policy_step.py", "figure_results.py"]

README = """# Supplementary material

Code, results, and registered analysis plans for "Where to Measure Next? Evaluating Feedback-Driven Region
Selection for Spatial Transcriptomics".

## Contents

| Path | Contents |
|---|---|
| `src/stare/` | Simulator, imputers, policies, metrics, and study-level statistics |
| `scripts/` | Experiments, registered analyses, and the scripts that write every table and figure |
| `tests/test_equations.py` | The paper's formulas programmed directly from their definitions and compared with the package |
| `results/` | Every result reported in the paper (`earlier_slide_set/`: the seven-slide pilot used in Appendices A and C) |
| `registered_plans/` | Verbatim copies of the five registered analysis plans; its README gives when each plan and its results were committed and maps the plans' names to the paper's terms |
| `sofisher_native_run/`, `sofisher_resume_patch/` | TensorBoard logs of the native SOFisher run and the resume patch used for it |
| `figures/` | Figure files the table scripts read or write |

## Paper to code

{paper_to_code}

## Regenerating every table and figure (no data download)

    pip install -e .
{tables}

The analysis scripts ({analyses}) recompute the summaries from the run files. Rerunning the experiments requires
the gated HEST-1k dataset (Hugging Face `MahmoodLab/hest`) and UNI2-h weights (`MahmoodLab/UNI2-h`); install
PyTorch for your CUDA version, then `pip install -r requirements.txt`. All settings and seeds are in
`src/stare/config.py`.

The registered plans use the names the code had when they were written; `registered_plans/README.md` maps them to
the paper's terms used in this package.
"""

PLANS_README = """# Registered analysis plans

Each stage's experiments, comparison families, and decision rules were committed before the experiments were run.
The files here are verbatim copies of those plans as first committed (excerpts for stages 1 to 4). Dates are from the project's version
history (ISO 8601); commit identifiers are withheld for anonymity.

| Stage | Plan | Plan committed | Results governed | Results first committed after the plan |
|---|---|---|---|---|
{rows}

Stage-1 result files existed earlier with results from a seven-slide pilot that the stage-1 plan superseded
(kept in `results/earlier_slide_set/`); the dates above are the first commits after the plan.

## Names

{names}
"""

NOTICE = """# Third-party notices

`sofisher_native_run/` holds TensorBoard logs from a native training run of SOFisher, and
`sofisher_resume_patch/apply_resume.py` adds checkpoint and resume support to a SOFisher clone. SOFisher is
distributed under the MIT License (Copyright (c) 2024 Heathcliff Ng); the full license text accompanies the
SOFisher repository.

HEST-1k and UNI2-h are gated on Hugging Face under their own terms. This package contains no HEST data files or
UNI weights; `results/slide_selection.json` lists a few metadata fields per selected slide (identifier, organ,
platform, pixel size, spot count), as in the paper's slide table.
"""


def section(md, title):
    m = re.search(rf"(?ms)^## {re.escape(title)}\s*\n(.*?)(?=^## |\Z)", md)
    return m.group(1).strip()


def collect():
    files = {}
    for pat in INCLUDE:
        for f in sorted(ROOT.glob(pat)):
            if f.is_file() and "__pycache__" not in f.parts:
                files[TOP + f.relative_to(ROOT).as_posix()] = f.read_bytes()

    repo_readme = (ROOT / "README.md").read_text(encoding="utf-8")
    plans = (ROOT / "registered_plans" / "README.md").read_text(encoding="utf-8")
    readme = README.format(paper_to_code=section(repo_readme, "Paper to code"),
                           tables="\n".join(f"    python -u scripts/{s}" for s in TABLES),
                           analyses=", ".join(f"`{s}`" for s in ANALYSES))
    files[TOP + "README.md"] = readme.encode()
    files[TOP + "THIRD_PARTY_NOTICES.md"] = NOTICE.encode()
    lic = (ROOT / "LICENSE").read_text(encoding="utf-8")
    files[TOP + "LICENSE"] = re.sub(r"Copyright \(c\) 2026 .*", "Copyright (c) 2026 Anonymous authors", lic).encode()

    # the plans README without commit identifiers (anonymity); dates and the name table are kept
    rows = []
    for line in plans.splitlines():
        if line.startswith("| ") and "`results/" in line:
            c = [x.strip() for x in line.strip("|").split("|")]
            rows.append(f"| {c[0]} | {c[1]} | {c[2].split(' (')[0]} | {c[3]} | {c[4].split(' (')[0]} |")
    names = section(plans, "Names").replace("Name in this repository", "Name in this package").replace(
        "The repository now uses", "This package uses")
    files[TOP + "registered_plans/README.md"] = (PLANS_README.format(rows="\n".join(rows), names=names)).encode()
    return files


def check(files):
    problems = []
    for name, data in files.items():
        if name.endswith(".py"):
            try:
                compile(data, name, "exec")
            except SyntaxError as e:
                problems.append(f"syntax {name}: {e}")
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError:
            text = data.decode("latin-1")
        low = (name + "\n" + text).lower()
        for p in FORBIDDEN:
            m = re.search(p, low)
            if m:
                problems.append(f"'{p}' in {name}: ...{low[max(0, m.start() - 40):m.end() + 40]!r}...")
        if name.endswith(".md") and HASH.search(text):
            problems.append(f"commit identifier in {name}")
    return problems


SMOKE = """import sys; sys.path.insert(0, 'src'); import numpy as np
from stare.simulator import Slide, AcquisitionSimulator
from stare.imputer import build_imputer
from stare.policies import REGISTRY, build_policy
rng = np.random.default_rng(0); R, G = 150, 60; lat = rng.normal(size=(R, 8))
emb = np.concatenate([lat, rng.normal(scale=.1, size=(R, 1528))], 1); W = rng.normal(size=(8, G))
ex = np.maximum(lat @ W + rng.normal(scale=.3, size=(R, G)), 0); hv = np.argsort(-ex.var(0))[:50]
s = Slide(tissue='t', region_coords=rng.uniform(0, 2000, (R, 2)), image_embeddings=emb, expression=ex, hvg_idx=hv, patient_id='p')
for n in REGISTRY:
    imp = build_imputer('graphflow'); sim = AcquisitionSimulator(s, imp, 0.05); st = sim.reset()
    pol = build_policy(n, imputer=imp) if n in ('error_reduction', 'residual') else build_policy(n)
    while not sim.done: st = sim.reveal(pol.select(st))
print('policies ok:', ', '.join(REGISTRY))
"""


def run(pkg, script):
    r = subprocess.run([sys.executable, f"scripts/{script}"], cwd=pkg, capture_output=True, text=True,
                       env={**__import__("os").environ, "PYTHONIOENCODING": "utf-8"})
    return None if r.returncode == 0 else f"{script} failed: {r.stderr[-600:]}"


def run_all(pkg, scripts):
    """Run scripts that do not read each other's output, four at a time; returns the errors."""
    with ThreadPoolExecutor(4) as ex:
        return [e for e in ex.map(lambda s: run(pkg, s), scripts) if e]


def reproduce(blob):
    with tempfile.TemporaryDirectory() as d:
        with zipfile.ZipFile(io.BytesIO(blob)) as z:
            z.extractall(d)
        pkg = Path(d) / "supplementary"
        r = subprocess.run([sys.executable, "-c", SMOKE], cwd=pkg, capture_output=True, text=True)
        if r.returncode:
            return [f"policy smoke test failed: {r.stderr[-400:]}"]
        print("   ", r.stdout.strip())
        (pkg / "figures").mkdir(exist_ok=True)
        (pkg / "paper" / "generated").mkdir(parents=True, exist_ok=True)
        before = {f: json.loads((pkg / "results" / f).read_text(encoding="utf-8"))
                  for f in ("stage1_summary.json", "stage2_summary.json", "stage2_comparator_inference.json",
                            "stage3_summary.json", "stage4_summary.json", "stage5_summary.json")}
        if (errs := run_all(pkg, ANALYSES)):
            return errs
        bad = [f for f, v in before.items() if json.loads((pkg / "results" / f).read_text(encoding="utf-8")) != v]
        print(f"    analyses: {len(before) - len(bad)}/{len(before)} summaries reproduce")
        # figure_results.py reads a file that posthoc_stage4.py writes, so it runs last; the others are independent
        if (errs := run_all(pkg, [s for s in TABLES if s != "figure_results.py"]) or run_all(pkg, ["figure_results.py"])):
            return errs
        n = 0
        for f in sorted((pkg / "paper" / "generated").glob("*.tex")):
            n += 1
            if f.read_bytes() != (ROOT / "paper" / "generated" / f.name).read_bytes():
                bad.append(f.name)
        print(f"    tables: {n - len([b for b in bad if b.endswith('.tex')])}/{n} byte-identical")
        return [f"does not reproduce: {b}" for b in bad]


def main():
    files = collect()
    problems = check(files)
    if problems:
        sys.exit("not written:\n  " + "\n  ".join(problems))
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for name in sorted(files):
            z.writestr(zipfile.ZipInfo(name, (2026, 1, 1, 0, 0, 0)), files[name], zipfile.ZIP_DEFLATED)
    blob = buf.getvalue()
    problems = reproduce(blob)
    if problems:
        sys.exit("not written:\n  " + "\n  ".join(problems))
    OUT.write_bytes(blob)
    print(f"wrote {OUT.relative_to(ROOT)}: {len(files)} files, {len(blob) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
