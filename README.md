# Off-Ball Run Decision Making

**SkillCorner X PySport Analytics Cup** · SkillCorner open data (20 A-League matches, tracking and dynamic events)

## Abstract

#### Introduction

Off-ball runs open space and create chances, but most evaluation looks only at the runs that were made.
That leaves two questions unanswered: *when* should a player have run, and *which* run, along *which* route,
was the best option at that moment? This project combines a model of **when** each run type is usually made
with models of **what** a run would achieve. For each player, run type and second of possession it answers:
is this a common moment for a run of type X, did the player make it, and what was the best run and route?

#### Methods

**Moments.** Every second of every player possession, each outfield teammate of the carrier is a row
(378,519 rows). The label is whether that player starts a run within the next second (1.65% of rows), with the
run's SkillCorner type (10 types, e.g. `run_ahead_of_the_ball`, `behind`, `overlap`).

**Pre-run encoder.** The 2 s before a moment become a sequence of player/ball graphs (position, velocity,
acceleration, runner and ball flags; kNN and hub edges). A graph transformer encodes each frame and a temporal
transformer encodes the sequence. Four heads share this encoder:

* **Run start:** P(run starts in the next 1 s), trained on 10% of negative moments with a prior correction.
* **Model B (type):** P(type X | a run starts).
* **Model A (route):** the route and duration of a run of a given type (a type token conditions the decoder).
* **Model C (value):** for each type, P(the next pass is retained) and the xThreat gained. Value = retention × xThreat.

**Common moments.** P(X) = P(run starts) × P(X | run). A moment is *common for X* when P(X) is in the top 5%
for that type. Its outcome is: made X, made another type, or no run.

**Best run.** Types with Model B probability ≥ 0.15 are plausible; the **optimal run** is the plausible type
with the highest value, with Model A's route for it. Comparing it with what the player did gives a value gap.

Matches are split 14 / 3 / 3 (train / val / test). Headline metrics are on the 3 test matches.

#### Results

| Model (test matches) | Result | Baseline |
|---|---|---|
| Run start: average precision / ROC-AUC | 0.238 / 0.935 | 0.089 / 0.820 (GBM on 39 hand-built features) |
| Model B: top-1 / top-3 type accuracy | 0.685 / 0.932 | 0.625 / 0.898 (LightGBM) |
| Model A: route error ADE / FDE (m) | 1.29 / 2.89 | 2.23 / 5.13 (constant velocity) |
| Model C: retention R² / xThreat R² | 0.658 / 0.564 | 0.636 / 0.576 (LightGBM) |

* **Common moments work as a "when".** Each type's common moments are 5% of moments but hold 77–93% of that
  type's runs. In the test matches, a type's common moments have 14–19× its base rate of runs.
* **The run made is usually the best plausible run.** For 58% of test runs the type made is the optimal type.
  `pulling_half_space` and `pulling_wide` runs are the ones most often beaten by `run_ahead_of_the_ball`.
* **Players.** Over all 20 matches, D. Arzani made 41 `run_ahead_of_the_ball` runs in common moments where
  22.3 were expected, the most above expected, and also leads on the 3 test matches alone, where the
  probabilities are out of sample. For `behind`, A. Kuen made 12 where 4.5 were expected.

<img src="docs/figures/common_moments.png" width="900" />

<img src="docs/figures/optimal_vs_made.png" width="520" />
<img src="docs/figures/players_scatter.png" width="900" />

A missed moment, re-scored from raw tracking in the notebook: the run ahead of the ball is the only plausible
run (p = 0.95). `cross_receiver` and `behind` would be worth more, but Model B finds them implausible here.

<img src="docs/figures/live_moment.png" width="700" />

#### Applications

* **Scouting and recruitment:** who makes the runs their situations call for, and who doesn't (runs above expected,
  per run type, with the moments behind each number).
* **Coaching:** pitch plots of a player's missed common moments with the optimal route drawn from where they stood.
* **Opposition analysis:** which run types a team's situations call for, and how often they are made.

#### Limits

* Values for run types nobody chose in a situation are extrapolations: Model C only sees the type made.
* Moments are scored up to 0.9 s before runs start; Model B's top-1 is 0.68 there against 0.75 at the start.
* P(X) per type is 0.58–1.39 × the observed counts; common moments use ranks within a type, not levels.
* Only runs that start during a player possession are on the grid (63% of runs; most of the rest start while a
  pass travels). 20 matches, so per-player numbers are small, especially on the 3 test matches.

## Notebook

[`analysis.ipynb`](analysis.ipynb) reproduces every number and figure above from the files committed in
`runs/`, with no data download and no GPU. Its last section downloads one test match and re-scores one moment
from raw tracking with the committed checkpoints; it matches the committed P(X) to 6 decimals.

## Setup

The trained checkpoints under `runs/` are stored with Git LFS. Run `git lfs install` once before cloning,
otherwise they arrive as small pointer files.

Python 3.12. Install a torch build for your machine first (CUDA for training), then:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install -e .
```

To open the notebook, also `pip install jupyter`.

## Rebuilding everything

Run from the repo root, in this order. The full rebuild takes several hours on one GPU and about 15 GB of disk
(the 2 s windows for every moment).

```powershell
python scripts/download_data.py            # raw files -> data/skillcorner, per-match caches -> data/open_v2
python scripts/build_grid.py               # moment grid and run-start labels -> data/grid/moments.parquet
python scripts/train_stage1a.py            # feature baseline for run start
python scripts/build_windows.py            # 2 s graph windows for every moment (~14 GB)
python scripts/train_stage1b.py            # run-start head on the encoder
python scripts/compare_stage1.py           # 1a vs 1b, paired bootstrap
bash scripts/phase3.sh                     # pre-run caches, labels, Models A (3 seeds), B, C and their evaluations
python scripts/score_type.py               # Model B at every moment
python scripts/common_moments.py           # P(X), common moments, calibration
python scripts/score_moments.py            # optimal run at every moment and at every actual run start
python scripts/player_summaries.py         # player tables, scatter, missed-moment plots
python -m pytest                           # includes checks against the original pipelines (needs downloaded data)
```

## Layout

- `analysis.ipynb`: results notebook
- `src/obrdm/data/`: download, the 14/3/3 match split, coordinates, the moment grid and labels, pre-run caches
- `src/obrdm/graphs/`: per-frame graphs, stacked encoder tensors, windows at grid moments
- `src/obrdm/models/`: `PreRunEncoder`, run-start head, Models A/B/C, losses
- `src/obrdm/scoring/`: `RunScorer`, two-stage P(X) and common moments
- `src/obrdm/players/`: player × run type summaries
- `scripts/`: one script per step; `viewer/`: run viewer
- `runs/`: checkpoints (Git LFS), metrics, player tables and plots
- `docs/`: [development log](docs/development_log.md), [stage-1 selection](docs/stage1_selection.md),
  [retraining check](docs/phase3_retrain.md); `PLAN.md`: the plan and decisions

## Credits

Builds on two earlier projects: *common-run-moments-modeling* (when runs are usually made) and the
*prerun-models* branch of *skill_corner_analytics_cup_tracking_data_research* (route, type and value models).
Data: SkillCorner open data.
