"""
Download SkillCorner open data and build the per-match open_v2 caches.

    python scripts/download_data.py [--matches 1886347 ...] [--raw-only]

1. Raw files for each match go to data/skillcorner/matches/<id>/ (metadata, dynamic events, phases of play,
   extrapolated tracking). The moment grid and the hand-built features read these directly.
2. data/open_v2/<id>.pkl holds the five frames returned by collect_data_from_matches([id]) (possessions,
   run_features, run-window tracking, player_team, merged), as in prerun-models. prepare_cache.py reads these.

Files and matches already on disk are skipped, so the script can be re-run after a network failure.
"""
import argparse
import os
import pickle
import sys
import time
import traceback

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from obrdm.config import OPEN_V2
from obrdm.data.download import list_matches, match_paths


def build_open_v2(mid):
    from obrdm.data.skillcorner import collect_data_from_matches
    path = OPEN_V2 / f"{mid}.pkl"
    if path.exists():
        print(f"[skip] open_v2 {mid}", flush=True)
        return
    t0 = time.time()
    possessions, run_features, tracking, player_team, merged = collect_data_from_matches([int(mid)])
    for c in tracking.select_dtypes("float64").columns:
        tracking[c] = tracking[c].astype("float32")
    tmp = path.with_suffix(".pkl.tmp")
    with open(tmp, "wb") as f:
        pickle.dump(dict(possessions=possessions, run_features=run_features, tracking=tracking,
                         player_team=player_team, merged=merged), f)
    os.replace(tmp, path)
    print(f"[ok]   open_v2 {mid}: {len(run_features)} runs, {len(tracking)} tracking rows, "
          f"{time.time() - t0:.0f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--matches", nargs="*", default=None)
    ap.add_argument("--raw-only", action="store_true", help="download raw files only, skip the open_v2 build")
    args = ap.parse_args()
    OPEN_V2.mkdir(parents=True, exist_ok=True)

    match_ids = [str(m) for m in args.matches] if args.matches else list_matches()
    print(f"{len(match_ids)} matches", flush=True)
    failed = []
    for mid in match_ids:
        try:
            match_paths(mid)                  # downloads whatever is missing
            if not args.raw_only:
                build_open_v2(mid)
        except Exception:
            failed.append(mid)
            print(f"[FAIL] {mid}", flush=True)
            traceback.print_exc()
    print("failed:", failed, flush=True)


if __name__ == "__main__":
    main()
