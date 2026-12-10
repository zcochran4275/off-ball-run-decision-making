# Off-Ball Run Decision Making

**SkillCorner X PySport Analytics Cup** · SkillCorner open data (20 A-League matches)

## Abstract

#### Introduction

Off-ball runs create space and chances, but most evaluation only looks at runs that were made. This project
asks three questions for every player, run type and second of possession: is this a moment where a run of
this type is usually made, did the player make it, and what was the best run and route available?

#### Methods

**Moments.** Every second of every player possession, each outfield teammate of the ball carrier is a row
(378,519 rows). The label is whether that player starts a run within the next second (1.65% of rows), and the
run's SkillCorner type (10 types, e.g. `run_ahead_of_the_ball`, `behind`, `overlap`).

**One encoder, four heads.** The two seconds before a moment become a sequence of player and ball graphs
(positions, velocities, accelerations). A graph transformer encodes each frame and a temporal transformer the
sequence. Four heads share it:

* **Run start:** P(a run starts in the next second).
* **Type (B):** P(type X | a run starts).
* **Route (A):** the path and duration of a run of a given type.
* **Value (C):** P(the next pass is retained) and the xThreat gained, for each type. Value = retention × xThreat.

**Common moments.** P(X) = P(run starts) × P(X | run). A moment is common for X when P(X) is in the top 5% for
that type. Its outcome is: made X, made another type, or no run.

**Best run.** Types with Model B probability ≥ 0.15 are plausible. The optimal run is the plausible type with
the highest value, drawn along Model A's route. The difference from what the player did is the value gap.

Matches are split 14 / 3 / 3 (train / validation / test); results are on the 3 test matches.

#### Results

| Test matches | Model | Baseline |
|---|---|---|
| Run start: average precision / ROC-AUC | 0.238 / 0.935 | 0.089 / 0.820 (GBM, 39 hand-built features) |
| Type: top-1 / top-3 accuracy | 0.685 / 0.932 | 0.625 / 0.898 (LightGBM) |
| Route: average / final error (m) | 1.29 / 2.89 | 2.23 / 5.13 (constant velocity) |
| Value: retention R² / xThreat R² | 0.658 / 0.564 | 0.636 / 0.576 (LightGBM) |

* Each type's common moments are 5% of moments but hold 77–93% of its runs, with 14–19× the base rate.
* For 58% of test runs, the type made was the optimal type. `pulling_half_space` and `pulling_wide` runs are
  most often beaten by `run_ahead_of_the_ball`.
* D. Arzani made 41 `run_ahead_of_the_ball` runs in common moments over all 20 matches where 22.3 were
  expected, the most above expected; the lead holds on the 3 test matches alone, where the probabilities
  are out of sample.

<img src="docs/figures/live_moment.png" width="700" />

*A missed common moment, re-scored from raw tracking. The run ahead of the ball is the only plausible run
(p = 0.95). `cross_receiver` and `behind` would be worth more, but are implausible in this situation.*

#### Applications

Scouting (who makes the runs their situations call for), coaching (missed moments with the optimal route drawn
from where the player stood) and opposition analysis (which runs a team's situations call for).

#### Limits

Values for types nobody chose are extrapolations, because Model C only sees the type made. Moments are scored
up to 0.9 s before runs start, which lowers type accuracy from 0.75 to 0.68. Only runs that start during a
possession are covered (63%). With 20 matches, per-player numbers are small.

## Running it in a clean environment

Needs Python 3.12, git and [Git LFS](https://git-lfs.com) (the trained checkpoints are stored with LFS).
Tested on Windows with a CPU-only PyTorch; no GPU is needed to reproduce the results.

```powershell
git lfs install
git clone https://github.com/zcochran4275/off-ball-run-decision-making.git
cd off-ball-run-decision-making
py -3.12 -m venv .venv                                    # macOS/Linux: python3.12 -m venv .venv
.\.venv\Scripts\activate                                  # macOS/Linux: source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
pip install -e . jupyter
```

**Reproduce the results** (about 2 minutes): open `analysis.ipynb`, or run it headless:

```powershell
jupyter nbconvert --to notebook --execute analysis.ipynb --output analysis_run.ipynb
```

Sections 1–6 rebuild every number and figure above from the outputs committed in `runs/`. Section 7 downloads
one test match (~60 MB) and re-scores one moment from raw tracking with the committed checkpoints, matching the
committed P(X) to 6 decimals.

**Browse the moments:** `python viewer/serve.py` opens the common-moments viewer. Pick a run type and a player,
step through their common moments in the test matches, and compare the actual run with every plausible type's
route and value.

**Rebuild everything from raw data** (several hours on one GPU; ~15 GB of disk). Install a CUDA build of
PyTorch instead of the CPU one, then run from the repo root:

```powershell
python scripts/download_data.py; python scripts/build_grid.py
python scripts/train_stage1a.py; python scripts/build_windows.py
python scripts/train_stage1b.py; python scripts/compare_stage1.py
bash scripts/phase3.sh                                    # Models A (3 seeds), B, C
python scripts/score_type.py; python scripts/common_moments.py
python scripts/score_moments.py; python scripts/player_summaries.py
python scripts/export_moment_viewer.py; python -m pytest
```

## Repository

`analysis.ipynb` (results) · `src/obrdm/` (data, graphs, models, scoring, player summaries) · `scripts/` (one
script per step) · `viewer/` · `runs/` (checkpoints, metrics, player tables) · `docs/` (development log, model
selection notes).

Builds on two earlier projects, *common-run-moments-modeling* and the *prerun-models* branch of
*skill_corner_analytics_cup_tracking_data_research*.
