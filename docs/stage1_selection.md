# Stage 1 selection: P(run starts in the next 1 s)

**Choice: 1b, the `PreRunEncoder` head** (`runs/stage1b`). It is better than 1a on every metric on both the val
and the test matches, by margins far outside the bootstrap intervals, and it reads the same pre-run windows as
Models A/B/C.

## Setup

- Grid: 379,191 rows (moment × eligible teammate, possessions only), 1.65% positive. Split 14 / 3 / 3 matches.
- **1a**: `HistGradientBoostingClassifier` on the 39 hand-built features from common-run-moments-modeling.
  Settings chosen on val log loss from a 12-setting grid: 400 iterations, 31 leaves, learning rate 0.05.
  Velocities are lagged as in the original (t-20 to t-10).
- **1b**: `PreRunEncoder` (hidden 64, runner readout, kNN 6, stride 2: the same encoder configuration as Model B) plus a
  one-logit head. Window: frames t-20 to t-1. Trained on every train positive plus 10% of train negatives
  (decision Q4), 30,505 windows; `log(0.1)` is added to the logit so probabilities refer to all moments.
  Best of 12 epochs on log loss over all val moments (epoch 5).
- Both are compared on the same rows: the 99.8% of moments that have a window (672 rows have no tracked frame in
  the 2 s before the moment, mostly right after a period starts).

## Results (`python scripts/compare_stage1.py`)

Difference 1b − 1a with 95% intervals from a paired bootstrap over possessions (1,000 resamples).

| Test matches (58,988 rows) | 1a | 1b | 1b − 1a [95% CI] |
|---|---|---|---|
| Average precision | 0.090 | 0.238 | +0.150 [+0.123, +0.179] |
| ROC-AUC | 0.820 | 0.935 | +0.115 [+0.101, +0.129] |
| Brier | 0.0152 | 0.0136 | −0.0016 [−0.0019, −0.0013] |
| Log loss | 0.0703 | 0.0541 | −0.0162 [−0.0180, −0.0144] |
| Run rate in the top 5% | 9.8% | 17.9% | +8.1 pts [+6.8, +9.4] |

Val matches show the same picture (AP 0.073 vs 0.224, ROC-AUC 0.810 vs 0.926).

Calibration of 1b on the test matches (deciles): predictions track the observed rate in every decile; the top
decile predicts 10.9% against 11.9% observed, and the overall mean is about 10% low (1.45% vs 1.60%). See
`runs/stage1_compare/calibration.png`.

## Is 1b only better because it sees later frames?

1a's velocities stop at t-10 (the common-run design); 1b's window runs to t-1, so 1b could partly be picking up a
run that is already starting before SkillCorner marks its `frame_start`. To check, 1a was retrained with velocities
from t-11 to t-1 (`python scripts/train_stage1a.py --vel_end 1`, `runs/stage1a_vel1`):

| Test matches | 1a (lagged) | 1a (to t-1) | 1b |
|---|---|---|---|
| Average precision | 0.091 | 0.113 | 0.238 |
| ROC-AUC | 0.820 | 0.869 | 0.935 |

The later frames help 1a a little; most of the gap is the model (the full 2 s of every player's and the ball's
motion against 39 summary features).

## Caveats

- **Run onset.** 1b sees motion up to the moment, so some of its highest probabilities are moments where the
  player is already accelerating into the run. "Common moment for X" then partly means "the run had started to
  show". This is the same information A/B/C use (their windows also end just before `frame_start`), so the stages
  stay consistent, but read the common moments with that in mind.
- 3 test matches only. 1b wins in each one (AP 0.231–0.249 against 0.070–0.108 for 1a;
  `runs/stage1_compare/per_match.csv`).
- Rows without a window (0.2%) get no `p_run`; Model B can't score them either, so Phase 4 drops them.

## Output

`runs/stage1b/scores.parquet`: `p_run` for every grid row with a window (match_id, frame_id, player_id, split).
Scores on the 14 train matches are in-sample (Q1).
