"""Checks that need no data: run-type mapping and the match split."""
import numpy as np

from obrdm.config import NUM_TYPES, RUN_TYPE_TO_INT, RUN_TYPES
from obrdm.data.split import match_split


def test_run_types():
    assert NUM_TYPES == 10 and RUN_TYPES == sorted(RUN_TYPES)
    # ids used by the prerun-models checkpoints
    assert RUN_TYPE_TO_INT["behind"] == 0 and RUN_TYPE_TO_INT["underlap"] == 9
    assert RUN_TYPE_TO_INT["run_ahead_of_the_ball"] == 7


def _prerun_match_split(match_ids, n_val=3, n_test=3, seed=0):
    """Verbatim copy of prerun-models src3/data.py:match_split (prerun stores match ids as strings)."""
    mids = sorted(set(match_ids))
    np.random.default_rng(seed).shuffle(mids)
    return mids[n_test + n_val:], mids[n_test:n_test + n_val], mids[:n_test]


def test_split_matches_prerun_models():
    ids = [str(1886347 + 13 * i) for i in range(20)]
    assert match_split(ids) == _prerun_match_split(ids)
    assert match_split([int(i) for i in ids]) == _prerun_match_split(ids)   # int ids give the same split
    train, val, test = match_split(ids)
    assert (len(train), len(val), len(test)) == (14, 3, 3)
    assert not (set(train) & set(val) or set(train) & set(test) or set(val) & set(test))
