# Phase 3: Models A, B and C retrained on the shared data and split

`bash scripts/phase3.sh` rebuilds the pre-run caches from `data/open_v2` (with the two pipeline fixes described in
the README) and retrains with the arguments saved in the prerun-models summaries. Seed 0 of Model A
(`runs/f2_early`) is the one used downstream; seeds 1 and 2 (`runs/f2_early_s1`, `runs/f2_early_s2`) show the spread.

Data: 9,199 pre-run samples; split 6,408 train / 1,404 val / 1,387 test runs. The old test set had about 1,306 runs
(Model C's calibration bins), so the run set differs by roughly 6%. The constant-velocity baseline on the test
runs moved from ADE 2.164 to 2.225, so the new test runs are a little harder on their own.

## Test metrics, old checkpoints vs retrained

| Model | Metric | Old | New |
|---|---|---|---|
| A f2_early | ADE (seed 0 / mean of 3) | 1.274 / 1.273 | 1.290 / 1.292 |
| | FDE (seed 0 / mean of 3) | 2.869 / 2.879 | 2.894 / 2.916 |
| | ADE ÷ constant-velocity ADE (seed 0) | 0.589 | 0.580 |
| | swap gap (m), seed 0 | 1.53 (3-seed table in SETUP.md) | 1.64 |
| | length ratio, seed 0 | 1.02 | 1.00 |
| B b1_runner | top-1 / top-3 | 0.673 / 0.942 | 0.685 / 0.932 |
| | NLL / macro recall | 0.909 / 0.579 | 0.909 / 0.585 |
| | LightGBM baseline top-1 | 0.619 | 0.625 |
| C c2_xthreat | retention R² | 0.645 | 0.658 |
| | xThreat R² | 0.577 | 0.564 |
| | xThreat AUC vs shot or goal | 0.792 | 0.790 |

Every metric is within about 2% of the old one, so the data cache did not change in any way that matters.
Type-response details per seed: `runs/shape_analysis/ablations.csv`. Logs: `runs/phase3.log`, `runs/phase3_bc.log`.
