# Stage 2: feasible design, residual policy, and feedback ablations: registered plan (excerpt)

Committed 2026-10-10T02:11:15-07:00. Verbatim excerpt of the pre-specified experiments, comparison families, and decision rules; motivation and interim notes in the same log entry are omitted. Names are those used in the code at the time; see the name table in `registered_plans/README.md`.

- New policy `residual_guided` (value-conditioned, aligned with reconstruction error): error-reduction form with the
  graphflow uncertainty replaced by (kNN-averaged leave-one-out ridge residual of measured values) x (1 - graph
  influence). Feedback ablation wrapper `FeedbackAblation` (permute = policy sees another region's values;
  constant = policy sees the slide mean). Selection rule unchanged by the wrapper.
- Part A: 22 slides x 6 budgets; per-policy per-slide PCC and recall for grid, k-means, var-greedy, MI-greedy,
  one-shot, scr2st, value_greedy (+_perm, +_const), residual_guided (+_perm).
- Part B (reconstruction positive control): 20 appended genes with a 3-hotspot field (radius 5% of diagonal), SD =
  alpha x median SD of the slide's top-50 genes, alpha in {0,1,2}; budgets 5,10%; NA pool + residual_guided (+_perm).

**Primary family (18 margins, Holm, exact study-cluster sign-flip, 95% cluster CIs reported as unadjusted):**
- Q1: residual_guided - LOSO_recon (PCC), 6 budgets.
- Q2: value_greedy - value_greedy_perm (recall); value_greedy - LOSO_detect (recall); value_greedy - scr2st (recall);
  each at 2/5/10/20%.
LOSO comparators are chosen per budget and objective from the five non-adaptive policies by mean performance on the
other studies. The per-slide maximum is kept only as a hindsight benchmark.
**Secondary (Holm within family):** residual_guided - residual_guided_perm (PCC, 6); value_greedy - value_greedy_const
(recall, 4); residual_guided - best_NA (PCC, 6); value_greedy - LOSO_recon (PCC, 4).
**Positive control B (descriptive):** sensitivity for reconstruction is considered shown if residual_guided - LOSO > 0
with a 95% cluster CI excluding 0 at alpha = 2 for either budget; if not, the paper states that the protocol's
sensitivity to reconstruction gains is not established.
**Decision rules:** Q1 benefit claimed only if a residual_guided - LOSO margin is > 0 with p_H < 0.05. Feedback benefit
for detection claimed only if value_greedy - value_greedy_perm > 0 with p_H < 0.05. Non-significant margins are
reported as "not established", with the MDE at 80% power, never as evidence of no effect.
