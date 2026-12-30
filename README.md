# Where to Measure Next?

**Evaluating feedback-driven region selection for spatial transcriptomics**

This repository holds the code, results, and registered analysis plans for the paper of the same name (Ayush Deo,
University of Southern California). It contains everything needed to check the paper's numbers. Every table and figure can be regenerated from the committed result files in a few minutes on a laptop,
with no data download.

<p align="center">
  <img src="assets/overview.svg" width="100%" alt="Three tissue sections side by side. A fixed design chooses all of its regions before any measurement and needs one sequencing round. A feedback policy chooses regions over four rounds, each from the values measured so far, waiting for sequencing between rounds. The same policy fed shuffled values is the ablation. At the end, each section's unmeasured regions are imputed.">
</p>
<p align="center"><sub>Schematic on a synthetic section with the same budget in each panel. The selections are computed with
simplified versions of the paper's rules, not drawn by hand. Every number below comes from the 22 real slides.</sub></p>

## The question

Spatial transcriptomics measures gene expression across a tissue section, but at a cost that often limits a study
to selected regions. Recent methods choose those regions sequentially: they measure a few, look at the expression,
and choose the next. Each round has to wait for sequencing, so the feedback is worth it only if it chooses better
regions than a design that could have been fixed in advance. Earlier evaluations compared these methods with random
selection, which a fixed design that spreads its regions evenly can also beat without any feedback.

The paper asks whether, within a slide, choosing each next region from the expression already measured improves
on the best fixed design for the same objective. It asks this for two objectives: reconstructing expression across
the whole section, and capturing molecularly heterogeneous regions.

## What we did

- **Simulator.** We used 22 human HEST-1k slides from 18 studies (prostate, kidney, lung, colon). Measuring a region
  reveals its recorded expression, and a fixed image encoder (UNI2-h) and imputer predict the rest of the section.
- **Two imputers.** The first links mainly regions that look alike. The second also uses physical distance, so a
  measurement informs the tissue beside it.
- **Strong comparators.** Each feedback policy was compared with the fixed design for its objective, chosen on
  held-out studies, and with a diversity sampler.
- **Feedback ablations.** Each policy was also run on permuted or constant values. If it does as well without
  informative values, the feedback was not what helped.
- **Study-level inference.** The 18 studies are the units of inference. We used study-cluster bootstrap intervals,
  exact sign-flip tests, and Holm adjustment within each registered family.
- **Positive controls.** Synthetic slides and genes injected into the real slides test whether the protocol can detect
  a gain from feedback when one exists.
- **Registration.** Each of the five analysis stages was committed before its experiments were run
  ([`registered_plans/`](registered_plans/)).

## What we found

| Question | Result |
|---|---|
| **RQ1** Reconstruction | A policy targeting the imputer's error fell significantly below the fixed design at small budgets (by 0.092 Pearson correlation at 0.5%). A version of its rule that ignores measured values trailed by similar amounts, so the selection rule caused the gap, not the feedback. |
| **RQ1** with a location-aware imputer | No feedback policy detectably beat the fixed design. A hybrid that gained on synthetic slides fell below it by 0.056 to 0.007, significantly at five of six budgets. |
| **RQ2** Heterogeneous regions | The registered policy did not detectably beat a fixed design. With settings chosen on other studies, it beat the registered fixed designs by 0.016 to 0.049 recall at 2–10% budgets, but not detectably the diversity sampler. |
| **RQ3** Feedback after a fixed design | Spending the last half or fifth of the budget on feedback never detectably beat the fixed design alone. This null has 80% power for gains of 0.02 correlation and 0.03 recall. |
| **RQ4** Batches and tiles (exploratory) | Batches of five regions neither eroded nor established a detection advantage. With 300 µm tiles, no feedback policy beat the fixed design (a looser null). |

Within simulated budgets, two imputers, and computational endpoints, no feedback policy we tested detectably beat the
strongest fixed design for either objective. The positive controls showed that the protocol can detect a reconstruction
gain, but on real slides only a strong one. Adaptive acquisition methods should therefore be benchmarked against
the strongest objective-matched fixed designs, against themselves without informative feedback, and with settings
chosen on held-out data.

<p align="center"><img src="figures/fig_policy_step.png" width="85%" alt="Figure 2 of the paper: one step of the local-variance policy (measured expression, local variance, distance to measured regions, score) and one step of the residual policy (prediction error at measured regions, mean error of similar regions, graph uncertainty, score)."></p>
<p align="center"><sub>Figure 2 of the paper: how each feedback policy turns its measurements into the next region (star), computed on a
synthetic slide. Red outlines mark the variable tissue, which the policies do not see.</sub></p>

<p align="center"><img src="figures/fig_reconstruction.png" width="100%" alt="Figure 4 of the paper: reconstruction accuracy by budget, the residual policy minus the feasible fixed design, and hybrids minus fixed designs."></p>
<p align="center"><img src="figures/fig_detection.png" width="100%" alt="Figure 5 of the paper: recall of the heterogeneous regions by budget, the effect of the measured values, and the local-variance policy minus fixed designs."></p>
<p align="center"><sub>Figures 4 and 5 of the paper: reconstruction (top) and finding heterogeneous regions (bottom) on the 22 real slides.
In the difference panels, values above zero favour feedback.</sub></p>

## Reproducing the paper

### 1. Tables and figures from the committed results (no data, a few minutes)

```bash
git clone https://github.com/ayushdeo/STARE.git
cd STARE
pip install -e .

# rerun the synthetic positive controls of Figure 3 (optional, about 12 minutes)
python scripts/control_synthetic_reconstruction.py
python scripts/control_synthetic_detection.py
python scripts/stage5_control.py

# recompute the registered analyses from the run files (optional: their outputs are committed)
python scripts/stage1_analysis.py
python scripts/stage2_analysis.py
python scripts/stage2_comparator_inference.py
python scripts/stage3_analysis.py
python scripts/stage4_analysis.py
python scripts/stage5_analysis.py

# write every table (paper/generated/) and figure (paper/*.pdf, figures/)
python scripts/tables_stage1.py
python scripts/tables_stage2.py
python scripts/tables_stage3.py
python scripts/tables_stage4.py
python scripts/tables_stage5.py
python scripts/posthoc_robustness.py
python scripts/posthoc_estimand.py
python scripts/posthoc_stage4.py
python scripts/claims_ledger.py
python scripts/figure_overview.py
python scripts/figure_policy_step.py
python scripts/figure_results.py
```

The regenerated tables are byte-identical to the committed ones, so `git status` shows no changes to
`paper/generated/`. Figure PDFs render identically and differ only in embedded timestamps. To compile the paper, run
`tectonic manuscript.tex` in `paper/`, or `pdflatex`, `bibtex`, `pdflatex`, `pdflatex`.

### 2. Tests (no data)

```bash
pip install -e ".[test]"
pytest tests
```

`tests/test_equations.py` programs the paper's prediction, selection, and scoring formulas directly from their definitions
and checks that they give the same values as the code that produced the results.

### 3. Rerunning the experiments (gated data, GPU)

The experiments need two gated resources on Hugging Face: the HEST-1k dataset
([`MahmoodLab/hest`](https://huggingface.co/datasets/MahmoodLab/hest)) and the UNI2-h encoder
([`MahmoodLab/UNI2-h`](https://huggingface.co/MahmoodLab/UNI2-h)). Request access to both, then log in with
`huggingface-cli login`. Install PyTorch for your CUDA version, then:

```bash
pip install -r requirements.txt
pip install -e .

python scripts/select_slides.py                        # the 22-slide selection (Section 3.2)
python scripts/unit_scale_audit.py                     # acquisition-unit audit (Appendix A)

python scripts/stage1_reconstruction.py                # stage 1
python scripts/stage1_detection.py
python scripts/stage1_competitors.py
python scripts/stage1_gene_sets.py
python scripts/stage1_batched.py
python scripts/stage2_experiments.py --part AB         # stage 2
python scripts/stage3_experiments.py --part HSR        # stage 3
python scripts/stage4_experiments.py --part ETPU       # stage 4
python scripts/stage5_experiments.py                   # stage 5 (about one night)
python scripts/posthoc_tuned_constant.py               # constant-feedback control at the tuned settings
```

Then run step 1 to recompute the analyses and tables. Settings and seeds are fixed in `src/stare/config.py`.
Slide embeddings and placements are cached under `cache/`, and the experiment scripts checkpoint after every slide
and resume where they stopped. The paper's runs used a laptop with an NVIDIA RTX 4070.

The native SOFisher run (Appendix N) used the authors' code with
[`sofisher_resume_patch/apply_resume.py`](sofisher_resume_patch/apply_resume.py), which adds checkpointing and
nothing else. Its training logs are in `sofisher_native_run/`, and `python scripts/sofisher_native_curve.py` (needs
`tbparse`) reads them.

## Paper to code

| Paper | Script | Result file |
|---|---|---|
| Slide set (Section 3.2, Appendix A) | `select_slides.py`, `unit_scale_audit.py` | `slide_selection.json`, `unit_scale_audit.json` |
| Acquisition loop example (Figure 1b) | `figure_overview.py` | none (synthetic slide) |
| One step of each feedback policy (Figure 2) | `figure_policy_step.py` | none (synthetic slide) |
| Reconstruction and detection results (Figures 4 and 5) | `figure_results.py` | `stage2_*.json` to `stage5_*.json` |
| Synthetic positive controls (Figure 3) | `control_synthetic_reconstruction.py`, `control_synthetic_detection.py`, `stage5_control.py` | `control_synthetic_*.json`, `stage5_control.json` |
| Stage 1 (Appendix D; RQ4 batches) | `stage1_*.py`; analysis `stage1_analysis.py` | `stage1_*.json` |
| Stage 2: RQ1 and RQ2 (Figures 4 and 5, Appendix G) | `stage2_experiments.py`, `stage2_analysis.py` | `stage2_runs.json`, `stage2_summary.json` |
| Comparator inference (Appendix F) | `stage2_comparator_inference.py` | `stage2_comparator_inference.json` |
| Stage 3: RQ3 and RQ4 (Figure 4c, Appendix I) | `stage3_experiments.py`, `stage3_analysis.py` | `stage3_runs.json`, `stage3_summary.json` |
| Stage 4 (Figures 4b and 5, Appendix J) | `stage4_experiments.py`, `stage4_analysis.py` | `stage4_runs.json`, `stage4_summary.json` |
| Stage 5: location-aware imputer (Figure 4, Appendix K) | `stage5_experiments.py`, `stage5_control.py`, `stage5_analysis.py` | `stage5_runs.json`, `stage5_control.json`, `stage5_summary.json` |
| Post hoc checks of the tuned policy (Appendix J) | `posthoc_stage4.py`; GPU part `posthoc_tuned_constant.py` | `stage4_posthoc.json`, `stage4_posthoc_runs.json` |
| Native SOFisher run (Appendix N) | `sofisher_native_curve.py` | `sofisher_native.json` |
| Post hoc robustness checks (Appendix O) | `posthoc_robustness.py` | `posthoc_robustness.json` |
| Equal-study-weight sensitivity (Appendix O) | `posthoc_estimand.py` | `posthoc_estimand.json` |
| Registered primary margins (Appendix P) | `claims_ledger.py` | `claims_ledger.json` |
| All tables and figures | `tables_stage1.py` to `tables_stage5.py`, `figure_*.py` | `paper/generated/`, `paper/*.pdf` |

Scripts are in `scripts/` and result files in `results/`. `results/earlier_slide_set/` holds the seven-slide pilot
used in Appendices A and C.

## Repository layout

| Path | Contents |
|---|---|
| `src/stare/` | Simulator, data loading, imputers, policies (`policies/`), metrics, study-level statistics |
| `scripts/` | Experiments, registered analyses, and the scripts that write every table and figure |
| `results/` | Every result reported in the paper |
| `registered_plans/` | Verbatim copies of the five registered plans, with the commits that date them |
| `paper/` | Manuscript source, bibliography, generated tables, and figures |
| `figures/` | PNG copies of the figures and the SOFisher curve the stage-1 table script copies into `paper/` |
| `sofisher_native_run/`, `sofisher_resume_patch/` | Native SOFisher training logs and the patch used for that run |
| `tests/` | Tests for the paper's equations, the statistics, policies, and data pipeline on synthetic slides |
| `tools/build_supplement.py` | Builds the anonymized supplementary archive submitted with the paper from this repository |

The registered plans use the names the code had when they were written. The table in
[`registered_plans/README.md`](registered_plans/README.md) maps them to the paper's terms used here.

## License

The code is released under the MIT License ([`LICENSE`](LICENSE)). HEST-1k and UNI2-h are not redistributed. Third-party
material is listed in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
