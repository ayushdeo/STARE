# Stage 5: a location-aware imputer and a reconstruction positive control: registered plan

Committed before the experiments below were run. Names are those used in the code (`registered_plans/README.md`).

## Purpose

Stages 1 to 4 scored reconstruction with one imputer, GraphFlow. Its neighbour graph is built from 64 standardised image
components and 2 coordinates scaled to [0, 1], so coordinates carry about 0.3% of the expected squared distance
between regions and the graph links regions that look alike more than regions that are close. If measurements cannot
inform nearby regions, feedback about where expression varies may have no route to a better reconstruction. No positive
control has shown that the protocol can detect a reconstruction gain. Stage 5 asks two questions:

1. Does the reconstruction conclusion hold under an imputer that uses location?
2. With such an imputer, can the protocol detect a reconstruction gain from feedback when one exists?

## What was known when this plan was written

- All stage-1 to stage-4 results on the same 22 slides. Stage 5 is therefore not an independent replication.
- Synthetic development slides (seeds 3000 to 3007), on which the imputer, the hybrid below, and the control script
  were developed. There, with short-range variation the image cannot predict, the hybrid beat the best of four fixed
  designs under the location-aware imputer (+0.025 to +0.085 PCC at amplitudes 2 and 3) and not under GraphFlow. The
  hybrid was chosen because it worked there.
- No real slide has been scored with the location-aware imputer or run with this hybrid.

## Methods fixed in advance

**Location-aware imputer (`spatial_gp`).** Per gene, a Gaussian process whose kernel mixes GraphFlow's image kernel with a
Matern-3/2 kernel on physical distance, plus noise. Predictions are averaged over a fixed grid (spatial share 0, 0.25,
0.5, 0.75, 1; lengthscale 1, 2, 4, 8 region pitches; noise share 0.05, 0.2, 0.5, 0.8, 0.95), each setting weighted by the
marginal likelihood of the gene's profiled values. No setting is tuned on any outcome. It is used only to score:
policies that consult an imputer still consult GraphFlow, so every policy's selections are identical under both imputers.

**Hybrid (`grid_lv`).** The first half of the budget from the grid design, the rest from the local-variance policy at its
registered settings (exploration weight 0.5, kernel width 0.1). With constant feedback this rule continues the grid, so
hybrid minus grid measures what the measured values add. `LocalVarianceGramPolicy` is an algebraically equal, faster
form of the local-variance policy.

## Experiments

**Synthetic control (`scripts/stage5_control.py`).** 24 new synthetic slides (seeds 5000 to 5023), 900 regions, 10%
budget, a withheld 20%; hidden variation with correlation length 1.0 and 1.5 pitches and amplitude 0, 1, 2, 3 inside two
discs covering about 20% of the slide. Selections are scored under both imputers.

**Part E (22 slides, budgets 0.5, 1, 2, 5, 10, 20%).** The stage-4 withheld set and budgets. Runs: the five non-adaptive
designs, diversity, residual and local-variance (each also with permuted feedback, seed 1), the stage-3 50%
reconstruction hybrid, and `grid_lv` (also permuted). Scores: withheld PCC and MSE over the top-50 genes under both
imputers, and ROI recall.

**Part C (22 slides, 10% budget): control on real slides.** 20 genes are added that vary over about one pitch inside two
random discs covering about 20% of the slide, with standard deviation 2, 4, or 8 times the median of the top-50 genes,
and the top-50 genes are recomputed. Runs: the five non-adaptive designs, residual, `grid_lv`, `grid_lv` permuted.

**Part G.** Share of GraphFlow's edges joining regions within two pitches, against random pairs.

**Gate.** On the first slide, GraphFlow scores of the policies shared with stage 4 must match the committed values within
0.005 PCC (recall for local-variance); otherwise the run stops. The same difference is reported for every slide.

## Analysis

As in stage 4: per-slide differences, 18 studies as the unit, exact sign-flip test, study bootstrap, Holm within each
family, minimum detectable effects. "Feasible" is the non-adaptive design with the best mean on the other studies, chosen
again under each imputer. The synthetic control treats slides as independent.

**Primary (12):** under the location-aware imputer, residual - feasible and `grid_lv` - feasible, 6 budgets each.
**Secondary (30):** under the location-aware imputer, `grid_lv` - grid, `grid_lv` - permuted, residual - permuted, and the
stage-3 hybrid - its base design; under GraphFlow, `grid_lv` - feasible; 6 budgets each.
**Control (3):** Part C, `grid_lv` - grid under the location-aware imputer, one margin per amplitude.
**Descriptive:** feasible design under the location-aware imputer minus under GraphFlow; the change of each margin with the
imputer; MSE; imputer weights; Part G; the remaining Part C margins.

## Decision rules

- **Synthetic control succeeds** if, under the location-aware imputer, `grid_lv` minus the hindsight best of four fixed
  designs has a 95% interval above zero at amplitude 3 for both correlation lengths, and is not above zero at amplitude
  0. All settings are reported whatever the outcome.
- **Real-slide control succeeds** if any control margin is positive with p_H < 0.05; the smallest such amplitude is
  reported. If it fails, the paper says so.
- **A reconstruction benefit of feedback** is claimed only for a positive primary margin with p_H < 0.05. If there is one,
  the paper's reconstruction conclusion is rewritten to say that the value of feedback depends on the imputer.
- **If no primary margin is positive with p_H < 0.05,** the paper states that the reconstruction conclusion holds under
  both imputers, with the minimum detectable effects and the outcome of both controls beside it.
- **If the location-aware imputer reconstructs the real slides worse than GraphFlow** under the feasible designs, that is
  reported next to every margin, and the margins are read as a robustness check rather than a better test.
- Stage-1 to stage-4 results and labels do not change. No slide is dropped after results are seen.
