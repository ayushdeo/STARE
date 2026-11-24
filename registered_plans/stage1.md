# Stage 1: expanded 22-slide set: registered plan (excerpt)

Committed 2026-10-06T19:17:03-07:00. Verbatim excerpt of the pre-specified experiments, comparison families, and decision rules; motivation and interim notes in the same log entry are omitted. Names are those used in the code at the time; see the name table in `registered_plans/README.md`.

**Pre-specified analysis for the expanded set (fixed now):**
1. Unit = native spot (`REGION_MODE="spot"`), all slides including the original 7 rebuilt in this mode.
2. Independence unit = HEST study (cluster). Primary test = two-sided cluster-level sign-flip
   randomization test of the mean margin; CI = cluster bootstrap (whole studies resampled). Tissue-
   stratified (equal-weight) estimate reported alongside. Slide-level fields kept for comparison.
3. Primary family (Holm, alpha = 0.05), 24 margins: 05 graphflow `ours_vs_best_nonadapt` (6 budgets);
   09 `value_greedy_{recon,detect}_vs_bestcover` (4 budgets x 2); 13 all batched/contiguous margins (10).
   Everything else (10, 12, other 05/09 margins) is secondary, Holm within experiment.
4. Decision rules. Reconstruction null confirmed if the primary reconstruction margins are <= 0 and none
   is significantly > 0 after Holm (a significantly negative margin strengthens it). Detection advantage
   claimed only where the detect margin is > 0 with Holm p < 0.05; if it holds at rs=1 but not at rs>=5 /
   contiguous, the claim stays "fragile to physical realism"; if rs>=5 becomes significant, we report the
   n=7 non-significance as a power artifact and revise that claim upward.
5. No slide is dropped after results are seen; any build failure is reported with the reason.
