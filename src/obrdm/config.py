"""Shared constants: paths, frame rate, run types and the match split. Every module and script reads these."""
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA = REPO_ROOT / "data"
RAW = DATA / "skillcorner"                 # raw SkillCorner open-data files, one folder per match
OPEN_V2 = DATA / "open_v2"                 # per-match pickles + pre-run caches (prerun-models layout)
RUNS = REPO_ROOT / "runs"                  # checkpoints and metrics

OPENDATA_RAW = "https://raw.githubusercontent.com/SkillCorner/opendata/master/data"
OPENDATA_LFS = "https://media.githubusercontent.com/media/SkillCorner/opendata/master/data"

FPS = 10
PITCH_LENGTH, PITCH_WIDTH = 105.0, 68.0

# All 10 SkillCorner off-ball run subtypes. The int mapping is the sorted order used by prerun-models
# (scripts/prepare_cache.py), so type ids in retrained checkpoints keep their meaning.
RUN_TYPES = sorted([
    "run_ahead_of_the_ball", "support", "coming_short", "dropping_off", "cross_receiver",
    "behind", "pulling_wide", "overlap", "pulling_half_space", "underlap",
])
RUN_TYPE_TO_INT = {t: i for i, t in enumerate(RUN_TYPES)}
NUM_TYPES = len(RUN_TYPES)

# Fixed 14 / 3 / 3 match split (see obrdm.data.split)
SPLIT_SEED, N_VAL, N_TEST = 0, 3, 3

# Moment grid (Phase 1): one moment every GRID_STEP frames, positive if a run starts in [t, t + LABEL_WINDOW)
GRID_STEP = 10
LABEL_WINDOW = 10
