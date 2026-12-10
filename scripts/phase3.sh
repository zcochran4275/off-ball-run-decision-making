#!/usr/bin/env bash
# Phase 3: rebuild the pre-run caches and retrain Models A (f2_early, seeds 0/1/2), B (b1_runner) and C (c2_xthreat)
# on the shared data and the 14/3/3 split. Arguments are those saved in the prerun-models summaries.
# Run from the repo root after scripts/download_data.py:   bash scripts/phase3.sh [python]
set -euo pipefail
PY=${1:-.venv/Scripts/python.exe}

$PY -W ignore scripts/prepare_cache.py --workers 12        # data/open_v2/cache/<id>.pkl: pre-run graphs per run
$PY -W ignore scripts/build_prerun_cache.py                # data/open_v2/prerun/<id>.pkl: + outcome labels
$PY -W ignore scripts/build_run_labels.py                  # data/open_v2/run_labels.pkl

F2="--epochs 12 --stride 2 --cv_scale 0.5 --per_type_head --dur_asym 2 --lam_con 2.0 --type_token --early_w 3"
$PY -W ignore scripts/train_traj.py --name f2_early    $F2 --seed 0
$PY -W ignore scripts/train_traj.py --name f2_early_s1 $F2 --seed 1
$PY -W ignore scripts/train_traj.py --name f2_early_s2 $F2 --seed 2
$PY -W ignore scripts/eval_type_response.py f2_early f2_early_s1 f2_early_s2

$PY -W ignore scripts/train_type.py --name b1_runner
$PY -W ignore scripts/train_value.py --name c2_xthreat
