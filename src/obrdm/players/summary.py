"""Phase 6: player x run type summaries over common moments.

Columns carried over from common-run-moments-modeling (player_common_runs.py), with possessions -> grid moments:
    common_moments, matches_with_common, eligible_moments, actual_runs (made X), expected_runs (sum of p_X over the
    common moments), runs_above_expected, actual_to_expected_ratio, common_run_rate_pct, xthreat of runs made
New:
    made_other, made_other_types   common-X moments where a run of another type started (Q3: its own category)
    missed                         common-X moments with no run in the next 1 s
    common_possessions, possessions_made_x, possessions_no_run
                                   the same at possession level: consecutive moments of one possession are
                                   usually one situation, so moment counts overstate distinct misses
    mean_value_gap                 optimal value - value of what was done (value of the type made; 0 for no run),
                                   over all common-X moments, and per outcome
    route_ade_vs_optimal, route_fde_vs_optimal   for runs of X made: actual route vs the optimal type's route
                                   at the run's exact start (Model A, cut at the real run length)
    route_ade_vs_same_type         actual route vs Model A's route for X itself
"""
import numpy as np
import pandas as pd

from obrdm.config import RUN_TYPES

KEY = ["match_id", "frame_id", "player_id"]


def join_scores(common, scored, runs):
    """One frame: common-moment flags and probabilities, scorer outputs per moment, and run-level route errors."""
    keep = KEY + [c for c in scored.columns if c.startswith(("value_", "optimal_", "typical_value", "origin_"))]
    df = common.merge(scored[keep], on=KEY, how="inner")
    r = runs[["match_id", "event_id", "route_ade_actual_type", "route_fde_actual_type", "route_ade_optimal_type",
              "route_fde_optimal_type", "optimal_type", "actual_value", "value_gap"]].rename(
        columns={"event_id": "run_event_id", "optimal_type": "optimal_type_at_start",
                 "actual_value": "actual_value_at_start", "value_gap": "value_gap_at_start"})
    df["run_event_id"] = df.run_event_id.astype(object)
    return df.merge(r, on=["match_id", "run_event_id"], how="left")


def value_done(df):
    """Value of what the player did at each moment: the made type's value (grid-moment scores), 0 for no run."""
    vals = df[[f"value_{t}" for t in RUN_TYPES]].to_numpy()
    tid = df.run_type.astype(object).map({t: i for i, t in enumerate(RUN_TYPES)})
    done = np.zeros(len(df))
    made = tid.notna().to_numpy()
    done[made] = vals[np.flatnonzero(made), tid[made].astype(int).to_numpy()]
    return done


def summarize(df, scope):
    """Player x run type table over the rows of df (already restricted to the scope's matches)."""
    df = df.copy()
    df["value_done"] = value_done(df)
    df["value_gap"] = df.optimal_value - df.value_done
    exposure = df.groupby("player_id").agg(player_name=("player_name", lambda s: s.mode().iloc[0]),
                                           primary_position=("position", lambda s: s.mode().iloc[0]),
                                           matches=("match_id", "nunique"), eligible_moments=("frame_id", "size"))
    out = []
    for t in RUN_TYPES:
        c = df[df[f"common_{t}"]].copy()
        o = c[f"outcome_{t}"].astype(str)
        made_x, other, miss = o.eq("made_X"), o.eq("made_other"), o.eq("no_run")
        g = c.assign(made_x=made_x, made_other=other, missed=miss,
                     xt_made=np.where(made_x, c.run_xthreat.astype(float), np.nan),
                     gap_missed=np.where(miss, c.value_gap, np.nan), gap_other=np.where(other, c.value_gap, np.nan),
                     gap_made=np.where(made_x, c.value_gap, np.nan),
                     ade_opt=np.where(made_x, c.route_ade_optimal_type, np.nan),
                     fde_opt=np.where(made_x, c.route_fde_optimal_type, np.nan),
                     ade_same=np.where(made_x, c.route_ade_actual_type, np.nan)).groupby("player_id")
        s = g.agg(common_moments=("frame_id", "size"), matches_with_common=("match_id", "nunique"),
                  actual_runs=("made_x", "sum"), expected_runs=(f"px_{t}", "sum"),
                  mean_common_probability=(f"px_{t}", "mean"), made_other=("made_other", "sum"),
                  missed=("missed", "sum"), runs_with_xthreat=("xt_made", "count"),
                  total_run_xthreat=("xt_made", lambda x: x.sum(min_count=1)), mean_run_xthreat=("xt_made", "mean"),
                  mean_value_gap=("value_gap", "mean"), mean_value_gap_missed=("gap_missed", "mean"),
                  mean_value_gap_made_other=("gap_other", "mean"), mean_value_gap_made_x=("gap_made", "mean"),
                  mean_optimal_value=("optimal_value", "mean"),
                  route_ade_vs_optimal=("ade_opt", "mean"), route_fde_vs_optimal=("fde_opt", "mean"),
                  route_ade_vs_same_type=("ade_same", "mean"))
        # possession level: consecutive common moments of one possession are usually the same situation
        poss = c.assign(made_x=made_x, any_run=made_x | other).groupby(["player_id", "match_id", "possession_event_id"])[
            ["made_x", "any_run"]].any().groupby("player_id").agg(
            common_possessions=("made_x", "size"), possessions_made_x=("made_x", "sum"),
            possessions_no_run=("any_run", lambda x: int((~x).sum())))
        s = s.join(poss)
        types = (c[other].groupby("player_id").run_type.agg(
            lambda x: ", ".join(f"{k}:{v}" for k, v in x.value_counts().items())))
        s = exposure.join(s, how="inner").join(types.rename("made_other_types"))
        for col in ("common_moments", "matches_with_common", "actual_runs", "made_other", "missed",
                    "runs_with_xthreat", "common_possessions", "possessions_made_x", "possessions_no_run"):
            s[col] = s[col].astype(int)
        s["runs_above_expected"] = s.actual_runs - s.expected_runs
        s["actual_to_expected_ratio"] = s.actual_runs / s.expected_runs.replace(0, np.nan)
        s["common_run_rate_pct"] = 100 * s.actual_runs / s.common_moments
        s["common_share_pct"] = 100 * s.common_moments / s.eligible_moments
        s.insert(0, "run_type", t)
        out.append(s.reset_index())
    res = pd.concat(out, ignore_index=True)
    res.insert(0, "scope", scope)
    return res


def missed_moments(df):
    """One row per (common-X moment with no run): the moment, p_X, and the optimal type, value and route origin."""
    rows = []
    for t in RUN_TYPES:
        c = df[df[f"common_{t}"] & df[f"outcome_{t}"].astype(str).eq("no_run")]
        rows.append(c[KEY + ["split", "player_name", "position", "team_id", "period", "possession_event_id",
                             f"px_{t}", "optimal_type", "optimal_value", "typical_value", f"value_{t}",
                             "origin_x", "origin_y"]].rename(columns={f"px_{t}": "p_X", f"value_{t}": "value_X"})
                    .assign(run_type=t))
    return pd.concat(rows, ignore_index=True)
