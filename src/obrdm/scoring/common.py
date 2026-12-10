"""Phase 4: two-stage probability of each run type at each grid moment, and the common moments per type.

p_X        = P(run starts in the next 1 s) [stage 1b] x P(type X | run) [Model B]
common X   = p_X in the top 5% of all scored moments for type X (per type, as in common-run-moments-modeling)
outcome_X  = for a common-X moment: "made_X", "made_other" (a run of another type started in the next 1 s)
             or "no_run"
"""
import numpy as np
import pandas as pd

from obrdm.config import RUN_TYPES

QUANTILE = 0.95


def two_stage(grid, p_run, p_type):
    """grid rows joined with p_run and p_type; adds p_<type>_x = p_run * p_<type> (prob. of type X in the next 1 s)."""
    key = ["match_id", "frame_id", "player_id"]
    df = grid.merge(p_run[key + ["p_run"]], on=key).merge(p_type, on=key)
    for t in RUN_TYPES:
        df[f"px_{t}"] = df.p_run * df[f"p_{t}"]
    return df


def common_moments(df, quantile=QUANTILE, threshold_rows=None):
    """Adds common_<type> and outcome_<type> columns; returns (df, thresholds DataFrame).

    threshold_rows: boolean mask of the rows the quantile is taken over (default: all rows).
    """
    df = df.copy()
    base = df if threshold_rows is None else df[threshold_rows]
    thresholds = []
    made = df.run_starts_next_1s.astype(bool).to_numpy()
    run_type = df.run_type.astype(object).to_numpy()
    for t in RUN_TYPES:
        thr = float(base[f"px_{t}"].quantile(quantile))
        common = df[f"px_{t}"].to_numpy() >= thr
        outcome = np.where(~made, "no_run", np.where(run_type == t, "made_X", "made_other"))
        df[f"common_{t}"] = common
        df[f"outcome_{t}"] = pd.Categorical(np.where(common, outcome, None),
                                            categories=["made_X", "made_other", "no_run"])
        thresholds.append(dict(run_type=t, quantile=quantile, threshold=thr, common_moments=int(common.sum()),
                               made_X=int((common & made & (run_type == t)).sum()),
                               made_other=int((common & made & (run_type != t)).sum()),
                               no_run=int((common & ~made).sum()),
                               runs_of_type=int((made & (run_type == t)).sum())))
    th = pd.DataFrame(thresholds)
    th["made_X_rate"] = th.made_X / th.common_moments
    th["share_of_type_runs_in_common"] = th.made_X / th.runs_of_type
    return df, th


def type_calibration(df, bins=10):
    """Per type: quantile bins of p_X against the observed rate of X starting in the next 1 s."""
    out = []
    for t in RUN_TYPES:
        y = (df.run_type.astype(object) == t).astype(int)
        p = df[f"px_{t}"]
        b = pd.qcut(p.rank(method="first"), bins, labels=False)
        g = pd.DataFrame(dict(y=y, p=p, bin=b)).groupby("bin").agg(n=("y", "size"), mean_p=("p", "mean"),
                                                                  observed=("y", "mean"))
        out.append(g.reset_index().assign(run_type=t))
    return pd.concat(out, ignore_index=True)
