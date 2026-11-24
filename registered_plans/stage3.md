# Stage 3: coverage-plus-feedback hybrids and batched acquisition: registered plan (excerpt)

Committed 2026-10-12T15:03:14-07:00. Verbatim excerpt of the pre-specified experiments, comparison families, and decision rules; motivation and interim notes in the same log entry are omitted. Names are those used in the code at the time; see the name table in `registered_plans/README.md`.

**Stage-3 experiments (scripts/21_stage3_experiments.py; analysis scripts/22_stage3_analysis.py):**
- Part H hybrids: first ceil(f x budget) regions from a FIXED coverage rule, the rest from feedback; f in {0.5, 0.8}.
  Reconstruction: k-means (0.5, 1%), MI-greedy (2-20%), then the residual policy. Detection: variance-greedy (2-10%),
  one-shot ranker (20%), then the local-variance policy. These rules are the stage-2 LOSO choices for most held-out
  studies, i.e. chosen on stage-2 data from the same slides (this favours the baseline). Verified: the hybrid's
  coverage phase is exactly the prefix of the rule's own full-budget selection (all 4 rules, both f, 2 budgets).
  Each hybrid also with permuted feedback, seeds 1, 2.
- Part S: extra permutation seeds for stage-2 ablations (local-variance seeds 1-4; residual seeds 1-2).
- Part R: rounds of 5 regions at 10% and 20%, local-variance with real and permuted (seeds 1, 2) feedback.

**Primary family (20, Holm; fixed-rule comparators, so the study-level sign-flip test is valid as specified):**
hybrid(f) - the same fixed rule for the whole budget: reconstruction (PCC) f in {0.5, 0.8} x 6 budgets, detection
(recall) f in {0.5, 0.8} x 4 budgets.
**Secondary (Holm within, 24):** hybrid - permuted-feedback hybrid (seed mean), both objectives (20); rounds of 5:
local-variance - fixed detection rule and - permuted (seed mean), 10% and 20% (4).
**Descriptive:** per-seed stage-2 ablation margins and their across-seed SD; seed-averaged ablation margins.
**Decision rule:** a hybrid benefit is claimed only for a positive margin with p_H < 0.05; otherwise "not
established", reported with CIs and the Holm-level MDE bound (alpha/20).
**Q3 framing:** batched results (stage 1 and Part R) are reported as an exploratory stress test, not a coequal
confirmatory answer.
