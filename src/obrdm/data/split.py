"""The one match split. Every script takes train / val / test matches from here."""
import json

import numpy as np

from obrdm.config import N_TEST, N_VAL, RAW, SPLIT_SEED


def match_split(match_ids, n_val=N_VAL, n_test=N_TEST, seed=SPLIT_SEED):
    """Same recipe as prerun-models src3/data.py:match_split: returns (train, val, test) match-id lists.

    Ids are compared as strings, so int and str ids give the same split.
    """
    mids = sorted({str(m) for m in match_ids})
    np.random.default_rng(seed).shuffle(mids)
    return mids[n_test + n_val:], mids[n_test:n_test + n_val], mids[:n_test]


def all_match_ids():
    """Match ids from the downloaded matches.json (run scripts/download_data.py first)."""
    path = RAW / "matches.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run scripts/download_data.py first")
    return [str(m["id"]) for m in json.loads(path.read_text(encoding="utf-8"))]


def get_split():
    """dict(train=[...], val=[...], test=[...]) for all downloaded matches."""
    train, val, test = match_split(all_match_ids())
    return dict(train=train, val=val, test=test)


def split_of(match_id, split=None):
    split = split or get_split()
    for name, mids in split.items():
        if str(match_id) in mids:
            return name
    raise KeyError(match_id)
