#!/usr/bin/env bash
# Full experiment queue. Each stage resumes/skips cached work, so re-running after an interruption is safe.
# A failing eval/tune/mismatch stage is logged and the queue continues (trainings are never blocked by eval bugs).
# Launch detached:   nohup setsid ./run_all.sh > run_all.log 2>&1 &
cd "$(dirname "$0")"
PY=${PY:-/home/user/miniconda3/envs/ddpm/bin/python}
FID_N=${FID_N:-10000}
HI_GRID="0.998 1.0 1.002 1.004 1.006 1.01 1.015"
log() { echo "[$(date '+%F %T')] $*"; }
stage() { local name="$1"; shift; log "START $name"; if "$@"; then log "OK    $name"; else log "FAILED $name (exit $?) -- continuing"; fi; }

# ---------- Phase 1 + Attempt 3 (baseline checkpoint only) ----------
stage "train baseline" $PY train.py --config configs/baseline.yaml
stage "eval baseline low-NFE"  $PY evaluate.py --rows baseline_ddpm baseline_ddim --nfe 20 50 100 --fid-samples $FID_N
$PY - <<'PYEOF' || true
import json, glob
r = {(d["row"], d["nfe"]): d["fid"] for d in map(lambda p: json.load(open(p)), glob.glob("results/metrics/baseline_*.json"))}
for k in (20, 50, 100):
    a, b = r.get(("baseline_ddpm", k)), r.get(("baseline_ddim", k))
    print(f"[sanity] NFE {k}: DDPM {a}  DDIM {b}  -> {'DDIM better (expected)' if a and b and b < a else 'CHECK: DDIM not better'}")
PYEOF
stage "tune eps attempt3 low"  $PY tune_eps_scale.py --rows attempt3_es --nfe 20 50 100 --n 2000
stage "eval attempt3 low"      $PY evaluate.py --rows attempt3_es --nfe 20 50 100 --fid-samples $FID_N
stage "mismatch baseline"      $PY analyze_mismatch.py --rows baseline_ddpm attempt3_es --nfe 1000 100 20 --allow-untuned
stage "mismatch baseline ddim" $PY analyze_mismatch.py --rows baseline_ddim --nfe 100 20
stage "eval baseline high-NFE" $PY evaluate.py --rows baseline_ddpm --nfe 1000 500 --fid-samples $FID_N
stage "tune eps attempt3 high" $PY tune_eps_scale.py --rows attempt3_es --nfe 1000 500 --n 1000 --grid $HI_GRID
stage "eval attempt3 high"     $PY evaluate.py --rows attempt3_es --nfe 1000 500 --fid-samples $FID_N
stage "report" $PY make_report.py

# ---------- Phase 2/3: remaining models ----------
for run in cosine ip combined; do stage "train $run" $PY train.py --config configs/$run.yaml; done
stage "eval attempts 1,2 low"  $PY evaluate.py --rows attempt1_cosine attempt2_ip --nfe 20 50 100 --fid-samples $FID_N
stage "tune eps combined low"  $PY tune_eps_scale.py --rows combined_ddpm combined_ddim --nfe 20 50 100 --n 2000
stage "eval combined low"      $PY evaluate.py --rows combined_ddpm combined_ddim --nfe 20 50 100 --fid-samples $FID_N
# pairwise ablation (no extra training: (1+2)=combined ckpt w/o ES, (1+3)=cosine ckpt+ES, (2+3)=ip ckpt+ES)
stage "tune eps pairs low"     $PY tune_eps_scale.py --rows pair13_cos_es pair23_ip_es --nfe 20 50 100 --n 2000
stage "eval pairs low"         $PY evaluate.py --rows pair12_cos_ip pair13_cos_es pair23_ip_es --nfe 20 50 100 --fid-samples $FID_N
stage "mismatch phase2/3"      $PY analyze_mismatch.py --rows attempt1_cosine attempt2_ip combined_ddpm --nfe 1000 100 20 --allow-untuned
stage "mismatch combined ddim" $PY analyze_mismatch.py --rows combined_ddim --nfe 100 20
stage "report" $PY make_report.py
stage "eval attempts 1,2 high" $PY evaluate.py --rows attempt1_cosine attempt2_ip --nfe 1000 500 --fid-samples $FID_N
stage "tune eps combined high" $PY tune_eps_scale.py --rows combined_ddpm --nfe 1000 500 --n 1000 --grid $HI_GRID
stage "eval combined high"     $PY evaluate.py --rows combined_ddpm --nfe 1000 500 --fid-samples $FID_N
# re-run mismatch for NFE 1000 ES rows now that lambda@1000 is tuned (earlier pass may have used lambda=1)
stage "mismatch ES@1000" $PY analyze_mismatch.py --rows attempt3_es combined_ddpm --nfe 1000 --force
stage "report" $PY make_report.py
log "ALL DONE"
