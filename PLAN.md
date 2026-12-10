# Off-Ball Run Decision Making — Combined Project Plan

Combine **common-run-moments-modeling** (when is a run usually made?) with the **prerun-models** branch of
**skill_corner_analytics_cup_tracking_data_research** (which run, along which route, and what is it worth?) into
one pipeline. For every player, every run type and every moment, it answers:

1. **Is this a common moment for run type X?** How likely is a run of type X to start here?
2. **Did the player make it?** Made X, made a different type, or made no run.
3. **What was the optimal run?** The best run type here and its route. For a run that was made, how does the
   actual route compare? For a run that was missed, what route should they have taken?

Player outputs: per run type, how often each player runs in common moments compared with what is expected, plus
the missed moments with the optimal route drawn for each.

---

## 1. Decisions (agreed 2026-12-09)

| Topic | Decision |
|---|---|
| Run types | All 10 SkillCorner subtypes: `behind`, `run_ahead_of_the_ball`, `overlap`, `underlap`, `cross_receiver`, `dropping_off`, `coming_short`, `support`, `pulling_wide`, `pulling_half_space` |
| Common-run model shape | **Two-stage**: P(X at moment) = P(run starts) × P(X \| run starts) |
| Moments | **Dense grid**: one moment **every 1 s (10 frames)** during a possession, for each eligible teammate |
| Positive label | The player starts a run (any of the 10 types) **within the next 1 s (10 frames)** |
| Stage 1 model | **Build both, compare:** (1a) extended gradient-boosting model on hand-built features, (1b) a new head on the shared `PreRunEncoder`. Pick one on held-out metrics |
| Stage 2 model | Model B (`TypeModel`) from prerun-models, which is already P(type \| run) |
| Optimal run | **`RunScorer` as-is**: value = retention × xThreat, ranked among plausible types (Model B ≥ 0.15, and the most likely type always counts). Route from Model A, cut at its predicted duration |
| Trajectory model | The final model `runs_prerun/gpu/f2_early` configuration |
| "Should have made X" | **Common-moment quantile**: P(X at moment) in the **top 5%** of all scored moments for type X (today's rule, applied per type) |
| Split | **Fixed 14 train / 3 val / 3 test** matches everywhere, using `src3.data.match_split(seed=0)` so it matches prerun-models |
| Models A/B/C | **Retrained** on the shared data cache and split, with the **same pre-run windows as now** (the 2 s ending at the exact run start) |
| Repo | `zcochran4275/off-ball-run-decision-making`, **public**, local folder `C:\Users\zcoch\off-ball-run-decision-making` |
| Code | **Copied into one new package.** The history stays in the two original repos |

---

## 2. What we're reusing

### From common-run-moments-modeling (`main` @ `9ea70e6`)
- `run_opportunities.py`: SkillCorner download, the midpoint snapshot builder and every hand-built feature
  (carrier, runner, defensive line, offside margin, passing-lane defenders, channels, thirds, etc.). This becomes
  the **stage 1a feature builder** once moved from midpoints to the 1 s grid.
- `forward_run_model.py`: the `HistGradientBoostingClassifier` setup, metrics (AP, ROC-AUC, Brier, top-5% run
  rate) and cache/fingerprint logic. This becomes **stage 1a**, switched from leave-one-match-out to the 14/3/3
  split.
- `player_common_runs.py`: quantile thresholds, actual vs expected, run de-duplication and xThreat joins. This
  becomes the **player summary**, generalized to the 10 types and the two-stage probability.

### From skill_corner_analytics_cup_tracking_data_research (`prerun-models` @ `8491b07`)
- `src2/get_data.py`, `scripts/download_data.py`: per-match caches (`data/open_v2/<id>.pkl`)
- `src2/model_building.py`: `Seq2SeqRunnerDataset` (pre-run windows), `build_graph_from_frame`,
  `stack_enc_graphs`, `StackedGraphs`
- `src3/encoders.py`: `PreRunEncoder`, shared by A/B/C and by the new stage 1b head
- `src3/heads.py`: `TrajectoryModel` (A), `TypeModel` (B), `ValueModel` (C2)
- `src3/labels.py`, `scripts/build_run_labels.py`: retention and danger/xThreat labels
- `src3/scorer.py`: `RunScorer`
- `scripts/train_traj.py`, `train_type.py`, `train_value.py`, `eval_type_response.py`, `score_runs.py`
- `viewer/`: run viewer, to be extended with missed-run moments

> Note: your local copy of the SkillCorner repo is on `main`. The `prerun-models` branch is on GitHub only, so it
> needs a `git fetch` and `git checkout prerun-models` before you can browse it locally (commands in §8).

---

## 3. Pipeline

```
SkillCorner open data (20 matches)
        │
        ├─► run events ──────────────────────────────► run table (10 types, retention, xThreat)
        │
        ▼
1 s moment grid (possessions × eligible teammates)
        │
        ├─► Stage 1:  P(run starts in next 1 s)        [1a GBM  vs  1b PreRunEncoder head → pick one]
        ├─► Stage 2:  P(type | run)                    [Model B]
        │       └─► P(X at moment) = Stage1 × Stage2  → top 5% per X = common moments for X
        ├─► RunScorer                                  [A routes, B plausibility, C retention × xThreat]
        │       └─► optimal type + route for the moment
        └─► Actual outcome: made X / made other type / no run (+ actual route if made)
                │
                ▼
Player × run type summary + missed-run gallery with optimal routes
```

---

## 4. Phases

### Phase 0: Repo scaffold
- Package layout (§6), `pyproject.toml`/`requirements.txt` merged from both repos (torch, torch-geometric,
  kloppy, scikit-learn, lightgbm, pandas, numpy, scipy, matplotlib, plotly)
- One copy of the SkillCorner downloader and the `data/` layout, using the `data/open_v2` caches
- One run-type list and int mapping (the sorted list from `prepare_cache.py`)
- One `match_split(seed=0)` in a shared module. Every script reads its split from there
- **Check:** both projects use attacking-left-to-right coordinates, but get there differently: common-run flips
  by the team's `attacking_side` per period, while prerun uses kloppy `static_home_away` and flips away-team
  runs. Write a test that the two give identical coordinates for the same player-frame before going further.

### Phase 1: Moment grid and labels
- For each `player_possession` event: moments at `frame_start, frame_start+10, …, ≤ frame_end`
- For each moment: one row per eligible teammate (outfield, not the carrier, tracked). Same eligibility rules
  as `make_snapshots` today
- Label: `run_starts_next_1s` = the player has an `off_ball_run` of any of the 10 types with
  `frame_start ∈ [t, t+10)`. Also store which type and the `event_id` so runs can be joined back
- With a 1 s grid and a 1 s window each run start lands in at most one moment, so there's no double counting
- **Coverage report** for each match: share of all runs that land on a grid moment, by type (runs that start
  outside a player possession won't; see open question Q2)
- **Deliverable:** `moments.parquet` (one row per moment × player), plus coverage JSON

### Phase 2: Stage 1, P(run starts)
- **1a (GBM):** port the hand-built feature code from `run_opportunities.py` to grid moments (velocities from
  the frames t−10/t−20, as today). Same model settings. Train on 14, early-stop/tune on 3 val, report on 3 test
- **1b (PreRunEncoder head):** the 2 s window ending at moment t (stride 2, kNN 6, the same encoder config as
  A/B/C) → binary head. Negatives = every non-run grid moment. This needs a new graph cache for the grid moments;
  budget disk and time from the existing prerun cache (about 16 GB for run windows only). Consider subsampling
  negatives **for training only**, with a prior-correction so probabilities stay calibrated (Q4)
- **Compare on the 3 test matches:** average precision, ROC-AUC, Brier, calibration curve, top-5% run rate.
  Pick the winner and write down why in `docs/stage1_selection.md`
- **Deliverable:** calibrated `p_run` for every grid moment in all 20 matches (in-sample on train matches; Q1)

### Phase 3: Retrain A, B, C on the shared data and split
- Same windows as now (the 2 s ending at the exact run start), same architectures
- **A:** `train_traj.py` with the `f2_early` arguments (`--epochs 12 --stride 2 --cv_scale 0.5 --per_type_head
  --dur_asym 2 --lam_con 2.0 --type_token --early_w 3`), seeds 0/1/2, then `eval_type_response.py`
- **B:** `train_type.py` (`b1_runner` config). Report top-1/top-3/NLL/macro recall against the prior and the
  LightGBM baseline, as now
- **C:** `train_value.py` (`c2_xthreat` config)
- **Check:** with the same split and data, metrics should land close to the existing checkpoints (f2_early test
  ADE ≈ 1.27, FDE ≈ 2.87; B top-1 ≈ 0.67). A large gap means the data cache changed
- **Deliverable:** checkpoints under `runs/` plus a metrics table

### Phase 4: Common moments per run type
- For each grid moment: `p_X = p_run × p_type[X]` for all 10 types
- Threshold per type at the 95th percentile of `p_X` over all scored moments (today's rule)
- Label each common-X moment: **made X**, **made other type Y**, or **no run**
- **Calibration check per type:** binned `p_X` against the observed rate of X starting in the next 1 s (on the
  test matches). This tests the two-stage product, not just each stage on its own

### Phase 5: Optimal run per moment
- Run `RunScorer(traj=<retrained A>, typ=<retrained B>, value=<retrained C>, min_prob=0.15)` on the 2 s window
  ending at each grid moment
- Store, for each moment: the value, retention and xThreat of every type; the plausible set; the optimal type; its
  route (cut at the predicted duration); `typical_value`
- For moments where a run was made: also score the 2 s window ending at the **actual run start**, to compare the
  actual route with Model A's route for the same type (ADE/FDE), and the actual type's value with the optimal
  type's value

### Phase 6: Player summaries
Per player × run type (the existing columns carried over):
- `common_moments`, `actual_runs` (made X), `expected_runs` (Σ p_X), `runs_above_expected`,
  `actual_to_expected_ratio`, `common_run_rate_pct`, xThreat of runs made (from SkillCorner events)

New columns:
- `made_other_type` in common-X moments, and which types
- `missed_common_moments` (no run), each with its optimal type and route
- `mean_value_gap` = optimal value − value of what was actually done (0 for no run; see Q3)
- For runs made: `route_ade_vs_optimal`, `route_fde_vs_optimal`

Outputs: CSV/parquet tables, a ranked scatter (actual/expected against value, like the current Plotly chart),
and per-player missed-run pitch plots

### Phase 7: Viewer
- Extend `viewer/` so you can step through **common moments per player**, showing the actual outcome, the optimal
  type and route, and every plausible type's route with retention/xThreat/value
- Filters: player, run type, made / other / missed, match, split

### Phase 8: Write-up
- README with method, results and limits; notebook `analysis.ipynb` reproducing the headline tables and figures

---

## 5. Risks and known limits
- **Counterfactual values aren't validated.** Values for types the player didn't choose come from Model C
  trained only on the chosen type (selection bias), as `scorer.py` already notes. Missed-run "optimal" values
  carry the same caveat.
- **Window mismatch.** A/B/C train on windows ending at the exact run start, but get scored at grid moments up to
  1 s earlier, and also at moments with no run. This is the shift you chose to accept; Phase 4's calibration check
  and a "score at grid moment vs at exact start" comparison on real runs will measure it.
- **f2_early open issues** (from `SETUP.md`): it over-reacts to run type in duration, length and speed, and its
  predicted turn angles are about half the real ones. Routes for missed runs inherit this.
- **Small held-out set.** 3 test matches, so per-player numbers on the test set alone will be thin (Q1).
- **Compute.** A 1 s grid × 10 teammates × about 20 matches is on the order of the current 169k rows or more, and
  stage 1b graphs for every moment are far larger than the run-only cache.

---

## 6. Repo layout

```
off-ball-run-decision-making/
├── PLAN.md
├── README.md
├── requirements.txt
├── src/obrdm/
│   ├── data/        download, caches, split, coordinates, run table, moment grid
│   ├── features/    hand-built features (from run_opportunities.py)
│   ├── graphs/      graph building + stacking (from src2/model_building.py)
│   ├── models/      encoders, heads A/B/C, stage1 GBM, stage1 encoder head
│   ├── scoring/     RunScorer, two-stage common moments, optimal run
│   ├── players/     player summaries
│   └── viz/         pitch plots, animations
├── scripts/         one script per phase step (download, build_grid, train_stage1_*, train_traj, …)
├── viewer/
├── runs/            checkpoints (Git LFS) + metrics
├── docs/
└── data/            not committed
```

---

## 7. Open questions (I need your call on these before the phase each one blocks)

- **Q1 (blocks Phase 6):** With the fixed 14/3/3 split, only the 3 test matches have out-of-sample
  probabilities. Should the player summaries use (a) the test matches only, (b) all 20 matches with in-sample
  scores on the train matches, or (c) both, reported separately?
  **Answer: (c) both, separately.**
- **Q2 (blocks Phase 1):** Grid moments only during `player_possession` events (as today), or also while the ball
  is in flight between possessions? Runs that start during a pass would otherwise never land on a grid moment.
  **Answer: possessions only.**
- **Q3 (blocks Phase 6):** In a common-X moment where the player made a **different** run type, does that count as
  a miss for X, as "made" (some run was made), or as its own category only?
  **Answer: its own category (default, not objected to).**
- **Q4 (blocks Phase 2, 1b):** Is it OK to subsample negative moments when training stage 1b, with a
  prior-correction so probabilities stay calibrated? If not, the graph cache has to cover every moment.
  **Answer: yes, subsample.**
- **Q5 (blocks Phase 0):** Checkpoints (`.pth`, `.joblib`) in a public repo: commit them as now, use Git LFS, or
  publish them as GitHub release assets?
  **Answer: Git LFS** (`.gitattributes`); per-moment tables over 20 MB stay gitignored and are regenerated.
- **Q6 (blocks Phase 3):** Retrain A with seeds 0/1/2 like `SETUP.md` (and which seed is used downstream), or
  only seed 0?
  **Answer: seeds 0, 1 and 2; seed 0 downstream.**

---

## 8. Commands for you to run

I can't run git or gh on your computer from this chat, so these are for you:

```powershell
# create the public GitHub repo from this folder
cd C:\Users\zcoch\off-ball-run-decision-making
git init -b main
git lfs install          # once per machine; checkpoints go through LFS (.gitattributes)
git add .
git lfs ls-files         # should list the 8 checkpoints under runs/
git commit -m "Combine common-run moments with pre-run models"
gh auth switch --user zcochran4275      # if gh is signed in to zcochran27 too
gh repo create zcochran4275/off-ball-run-decision-making --public --source . --push

# get the prerun-models branch locally
cd C:\Users\zcoch\skill_corner_analytics_cup_tracking_data_research
git fetch origin
git checkout prerun-models
```
