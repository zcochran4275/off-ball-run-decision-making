# Development log

Phase-by-phase notes from building the pipeline (plan: [PLAN.md](../PLAN.md)).

- **Phase 0 (scaffold): done.** Code from both projects is in one package. The match split is
  train 14 / val `1899585 2007721 2013725` / test `1927964 2017461 1959846`. The common-run and prerun coordinate
  conventions agree to within 1e-13 m on match 1927964 (`tests/test_coordinates.py`).
- **Phase 1 (moment grid): done.** `python scripts/build_grid.py` writes `data/grid/moments.parquet`, per-match
  coverage JSON and `coverage_summary.csv`. Moments fall only during player possessions (decision Q2).
  There are 379,191 rows over 20 matches, and 1.65% start a run in the next 1 s. 6,275 of the 9,898 runs (63%)
  land on a grid moment. Of the runs that miss, 77% start between possessions (mostly while a pass is travelling),
  20% are by a player with no row at that moment (usually the carrier), and 3% start in the other team's possession. Coverage
  by type ranges from 47% (`dropping_off`, `underlap`) to 79% (`behind`).
- **Phase 2 (stage 1, P(run starts in the next 1 s)): done. 1b, the encoder head, is selected.** On the test
  matches it scores AP 0.238 and ROC-AUC 0.935, against 0.090 and 0.820 for the 1a GBM. See
  [docs/stage1_selection.md](stage1_selection.md). Steps: `scripts/train_stage1a.py`,
  `scripts/build_windows.py` (pre-run windows for every moment, ~14 GB, reused in Phase 5),
  `scripts/train_stage1b.py`, `scripts/compare_stage1.py`.
- **Pipeline fixes compared with prerun-models** (both in `add_velocity_acceleration_to_tracking`; `legacy=True`
  restores the old behaviour). Ball velocity and acceleration are now taken frame by frame. Before, they were
  taken across rows sorted by player id as a string, which corrupted one frame of the ball's features in some
  windows. Directions of zero-length vectors are now 0. Before, they came from rounding noise and so differed
  between readers. The `open_v2` caches have to be rebuilt with these fixes before Phase 3.
- **Phase 3 (A, B and C retrained): done.** `bash scripts/phase3.sh`. Every test metric is within about 2% of the
  old checkpoints (A ADE 1.290, FDE 2.894; B top-1 0.685; C retention R² 0.658, xThreat R² 0.564). See
  [docs/phase3_retrain.md](phase3_retrain.md).
- **Phase 4 (common moments per type): done.** `scripts/score_type.py` (Model B at every grid moment), then
  `scripts/common_moments.py`: P(X) = p_run × p_type[X], and each type's top 5% are its common moments
  (18,926 per type). Those common moments contain 77% (`run_ahead_of_the_ball`) to 93% (`dropping_off`) of each
  type's runs that land on the grid. In the test matches, the predicted number of runs of a type is 0.58–1.39 ×
  the observed number. `cross_receiver` and `underlap` are under-predicted; `behind` and `pulling_wide` are
  over-predicted. Outputs are in `runs/common_moments/` (`moments.parquet` has every scored row's probabilities,
  common flags and outcome: made X / made another type / no run).
- **Phase 5 (optimal run per moment): done.** `scripts/score_moments.py` runs RunScorer (A f2_early, B b1_runner,
  C c2_xthreat, plausible types p ≥ 0.15) on every grid moment (378,519) and on every actual run at its exact start
  (9,199). Test runs: Model A's route for the actual type has ADE 1.29 / FDE 2.89 m; the type made is the optimal one
  in 58% of runs; mean value gap (optimal − made) 0.0014. Shift check, 5,855 runs on the grid: the grid moment
  (up to 0.9 s before the start) gives Model B top-1 0.68 vs 0.75 at the exact start, the same optimal type 79% of
  the time, and value correlation 0.97. Outputs in `runs/scored_moments/` (per-moment table, optimal routes, all 10
  routes for common moments).
- **Phase 6 (player summaries): done.** `scripts/player_summaries.py` writes `runs/players/summary_test.csv`
  (3 test matches, out-of-sample) and `summary_all.csv` (all 20; in-sample on the 14 train matches), one row per
  player × type: common moments and possessions, made X, expected, made another type (own category), missed, value
  gaps by outcome, route error against the optimal route. Plus `missed_moments.parquet`, an interactive scatter per
  scope and pitch plots of each type's most-missing players' highest-P(X) missed moments with the optimal route.
  Moment counts overstate distinct situations about 1.7×, so the possession-level columns are the ones to quote.
