#!/usr/bin/env bash
# 1-epoch dry run of the full pipeline: train -> tune eps-scale -> sample/FID/grids -> mismatch -> report.
# Uses the dry-run checkpoint for every row; writes to results_dryrun/.
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-/home/user/miniconda3/envs/ddpm/bin/python}
export RESULTS_DIR=./results_dryrun
MAP="baseline=dryrun cosine=dryrun ip=dryrun combined=dryrun"
rm -rf results_dryrun checkpoints_dryrun
$PY -m tests.sanity_check
$PY train.py --config configs/dryrun.yaml
$PY tune_eps_scale.py --rows attempt3_es combined_ddpm combined_ddim --nfe 20 --n 512 --grid 1.0 1.01 --run-map $MAP
$PY evaluate.py --rows all --nfe 20 50 --fid-samples 1000 --run-map $MAP --allow-untuned
$PY analyze_mismatch.py --rows baseline_ddpm baseline_ddim attempt3_es --nfe 50 20 --n 512 --run-map $MAP --allow-untuned
$PY make_report.py
echo "DRY RUN OK"; ls -R results_dryrun | head -50
