"""Metrics shared by both stage 1 candidates (same definitions as common-run-moments-modeling)."""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score


def stage1_metrics(y, p):
    y, p = np.asarray(y).astype(int), np.clip(np.asarray(p, dtype=float), 1e-7, 1 - 1e-7)
    top = p >= np.quantile(p, 0.95)
    return dict(rows=int(len(y)), base_rate=float(y.mean()), mean_p=float(p.mean()),
                average_precision=float(average_precision_score(y, p)), roc_auc=float(roc_auc_score(y, p)),
                brier=float(brier_score_loss(y, p)), log_loss=float(log_loss(y, p)),
                top_5pct_run_rate=float(y[top].mean()))


def per_match_metrics(df, y="run_starts_next_1s", p="p_run"):
    return pd.DataFrame([dict(match_id=m, **stage1_metrics(g[y], g[p])) for m, g in df.groupby("match_id")])


def calibration_table(y, p, bins=10):
    """Bins by predicted-probability quantile: mean predicted vs observed rate."""
    d = pd.DataFrame(dict(y=np.asarray(y).astype(int), p=np.asarray(p, dtype=float)))
    d["bin"] = pd.qcut(d.p.rank(method="first"), bins, labels=False)
    return d.groupby("bin").agg(n=("y", "size"), mean_p=("p", "mean"), observed=("y", "mean")).reset_index()
