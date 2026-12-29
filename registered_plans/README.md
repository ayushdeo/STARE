# Registered analysis plans

Each stage's experiments, comparison families, and decision rules were committed before the experiments were run.
The files here are verbatim copies of those plans as first committed (excerpts for stages 1 to 4); the full entries can
be read from the history, e.g. `git show <plan commit>:docs/ITERATION_LOG.md`.

| Stage | Plan | Plan committed (commit, file) | Results governed | Results first committed after the plan |
|---|---|---|---|---|
| 1 | [`stage1.md`](stage1.md) | 2026-10-06T19:17:03-07:00 (`dc68bdb`, `docs/ITERATION_LOG.md`) | `results/stage1_reconstruction_graphflow.json` | 2026-10-09T09:27:41-07:00 (`3bd63a6`) |
| 1 | [`stage1.md`](stage1.md) | 2026-10-06T19:17:03-07:00 (`dc68bdb`, `docs/ITERATION_LOG.md`) | `results/stage1_detection.json` | 2026-10-09T09:27:41-07:00 (`3bd63a6`) |
| 2 | [`stage2.md`](stage2.md) | 2026-10-10T02:11:15-07:00 (`975b997`, `docs/ITERATION_LOG.md`) | `results/stage2_runs.json` | 2026-10-12T09:21:39-07:00 (`c4d3326`) |
| 3 | [`stage3.md`](stage3.md) | 2026-10-12T15:03:14-07:00 (`8005f18`, `docs/ITERATION_LOG.md`) | `results/stage3_runs.json` | 2026-10-14T23:40:17-07:00 (`57cbbe3`) |
| 4 | [`stage4.md`](stage4.md) | 2026-11-02T23:00:14-08:00 (`36a7e96`, `docs/STAGE4_PLAN.md`) | `results/stage4_runs.json` | 2026-11-10T19:28:02-08:00 (`2307e80`) |
| 5 | [`stage5.md`](stage5.md) | 2026-12-28T22:36:01-08:00 (`cc23c20`, `registered_plans/stage5.md`) | `results/stage5_control.json` | 2026-12-28T22:43:15-08:00 (`dcd8fa7`) |
| 5 | [`stage5.md`](stage5.md) | 2026-12-28T22:36:01-08:00 (`cc23c20`, `registered_plans/stage5.md`) | `results/stage5_runs.json` | 2026-12-29T06:43:54-08:00 (`da3e8aa`) |

Stage-1 result files existed earlier with results from a seven-slide pilot that the stage-1 plan superseded
(kept in `results/earlier_slide_set/`); the dates above are the first commits after the plan.

## Names

The plans use the names the code had when they were written. The repository now uses the paper's terms:

| Name in the paper | Name in this repository | Name in the registered plans |
|---|---|---|
| local-variance policy | `local_variance` | `value_greedy` |
| residual policy | `residual` | `residual_guided` |
| error-reduction (sequential fixed design) | `error_reduction` | `greedy_ig`, `ours_*` keys |
| maximum-uncertainty | `max_uncertainty` | `adaptive_uncertainty` |
| diversity sampler (SCR2-ST objective) | `diversity` | `scr2st` |
| ROI-seeking sampler (SOFisher objective) | `roi_seeking` | `sofisher` |
| one-shot ranker | `oneshot` | `oneshot` |
| feasible design (leave-one-study-out) | `feasible` | `LOSO` |
| RQ1, RQ2, RQ4 | `RQ1`, `RQ2`, `RQ3` in keys | `Q1`, `Q2`, `Q3` |
| stage-1 experiments and analysis | `scripts/stage1_*.py` | scripts 05, 09, 10, 12, 13, 14 |
| stage-2 experiments and analysis | `scripts/stage2_*.py` | scripts 17, 18 |
| stage-3 experiments and analysis | `scripts/stage3_*.py` | scripts 21, 22 |
| stage-4 experiments and analysis | `scripts/stage4_*.py` | scripts 27, 28 |
| stage-5 experiments and analysis | `scripts/stage5_*.py` | same names |
| grid hybrid (stage 5) | `grid_lv` | `grid_lv` |
| graph imputer | `graphflow` | GraphFlow |
| location-aware imputer (stage 5) | `spatial_gp` | `spatial_gp` |

In result keys, RQ3 denotes the batched-acquisition question, which the paper numbers RQ4.
