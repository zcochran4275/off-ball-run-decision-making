"""Download SkillCorner open data into data/skillcorner (one copy, shared by every stage).

Layout (same as common-run-moments-modeling):
    data/skillcorner/matches.json
    data/skillcorner/matches/<id>/<id>_match.json
    data/skillcorner/matches/<id>/<id>_dynamic_events.csv
    data/skillcorner/matches/<id>/<id>_phases_of_play.csv
    data/skillcorner/matches/<id>/<id>_tracking_extrapolated.jsonl
"""
import json
import shutil
from urllib.request import urlopen

import pandas as pd

from obrdm.config import OPENDATA_LFS, OPENDATA_RAW, RAW

FILES = {"metadata": "match.json", "events": "dynamic_events.csv",
         "phases": "phases_of_play.csv", "tracking": "tracking_extrapolated.jsonl"}


def download(relative, timeout=180):
    """Fetch data/<relative> from the SkillCorner opendata repo unless it is already on disk."""
    path = RAW / relative
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    base = OPENDATA_LFS if relative.endswith(".jsonl") else OPENDATA_RAW
    print("Downloading", relative, flush=True)
    tmp = path.with_suffix(path.suffix + ".part")
    try:
        with urlopen(f"{base}/{relative}", timeout=timeout) as response, tmp.open("wb") as out:
            shutil.copyfileobj(response, out)
        tmp.replace(path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    return path


def match_paths(match_id, download_missing=True):
    """dict of local paths for one match's four files."""
    mid = str(match_id)
    rel = {k: f"matches/{mid}/{mid}_{suffix}" for k, suffix in FILES.items()}
    if download_missing:
        return {k: download(r) for k, r in rel.items()}
    return {k: RAW / r for k, r in rel.items()}


def list_matches():
    """All match ids in the open-data release (downloads matches.json once)."""
    return [str(m["id"]) for m in json.loads(download("matches.json").read_text(encoding="utf-8"))]


def load_inputs(match_id):
    """(metadata dict, events DataFrame, phases DataFrame, paths) for one match."""
    paths = match_paths(match_id)
    meta = json.loads(paths["metadata"].read_text(encoding="utf-8"))
    return (meta, pd.read_csv(paths["events"], low_memory=False),
            pd.read_csv(paths["phases"]), paths)
