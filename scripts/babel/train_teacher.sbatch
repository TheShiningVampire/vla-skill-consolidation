#!/usr/bin/env bash
# One MoT teacher on one GPU: train (resuming a preempted run of the same spec+task), then checkpoint-selection rollouts
# on official selection init states 0-9 for every exported expert npz. Preemptible: rerunning continues where it stopped.
#   SPEC=configs/training/<spec>.yaml IDX=<libero-90 index> sbatch scripts/babel/train_teacher.sbatch
#   (or through scripts/babel/race_submit.sh). Optional: SELECT_STEPS="500 1000 ..." (default: every exported step),
#   SELECT_REPS (2), SELECT_MODES (ode).
#SBATCH --job-name=mot-teacher
#SBATCH --gres=gpu:1
#SBATCH --constraint=VRAM_48GB|VRAM_80GB|VRAM_96GB|VRAM_141GB
#SBATCH --cpus-per-task=8
#SBATCH --mem=60G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%j.out
#SBATCH --signal=B:TERM@120
set -euo pipefail
source scripts/babel/race_claim.sh
export CLVLA_GPU="${CUDA_VISIBLE_DEVICES%%,*}" CLVLA_USE_GPU=1
# Each job owns its GPU: keep the trainer lock job-local (the default, outputs/, would serialise all jobs across nodes).
export CLVLA_TRAINING_LOCK_DIR="${SLURM_TMPDIR:-${TMPDIR:-/tmp}}/clvla-lock-${SLURM_JOB_ID:-$$}"
mkdir -p "$CLVLA_TRAINING_LOCK_DIR"
source env.sh
: "${SPEC:?set SPEC}" "${IDX:?set IDX}"
echo "[teacher] host $(hostname) job ${SLURM_JOB_ID:-} gpu $CLVLA_GPU spec $SPEC idx $IDX commit $(git rev-parse --short HEAD)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
NAME=$(scripts/py-policy -c "import yaml,sys; print(yaml.safe_load(open(sys.argv[1]))['name'])" "$SPEC")
TAG=$(printf "%s-t%03d" "$NAME" "$IDX")
find_run() { { ls -d outputs/specialists/*_"$TAG" 2>/dev/null || true; } | sort | tail -1; }   # no match is not an error
status_of() { scripts/py-policy -c "import json,sys; print(json.load(open(sys.argv[1])).get('status',''))" "$1/summary.json" 2>/dev/null || true; }

RUN=$(find_run)
if [ -n "$RUN" ] && [ "$(status_of "$RUN")" = completed ]; then
  echo "[teacher] $RUN already trained"
else
  RESUME=()
  if [ -n "$RUN" ]; then
    if ls -d "$RUN"/checkpoints/*/openpi/[0-9]* >/dev/null 2>&1; then
      RESUME=(--resume-dir "$RUN"); echo "[teacher] resuming $RUN"
    else
      mkdir -p outputs/specialists/_no_checkpoint; mv "$RUN" outputs/specialists/_no_checkpoint/
      echo "[teacher] moved $RUN (stopped before its first checkpoint) to outputs/specialists/_no_checkpoint/"
    fi
  fi
  scripts/py-policy scripts/train_specialists.py --spec "$SPEC" --indices "$IDX" --execute "${RESUME[@]}"
  RUN=$(find_run)
fi
[ "$(status_of "$RUN")" = completed ] || { echo "[teacher] training did not complete: $RUN"; exit 1; }

POS=$(scripts/py-policy -c "
import sys, yaml
m = yaml.safe_load(open('configs/task_manifest.yaml'))
rows = m['tasks'] if isinstance(m, dict) and 'tasks' in m else m
print(next(r['position'] for r in rows if int(r['libero_90_index']) == int(sys.argv[1])))" "$IDX")
SEL="$RUN/selection"; mkdir -p "$SEL/logs"
for npz in "$RUN"/expert_npz/expert_*.npz; do
  step=$((10#$(basename "$npz" .npz | sed 's/expert_//')))
  if [ -n "${SELECT_STEPS:-}" ] && ! grep -qw "$step" <<<"$SELECT_STEPS"; then continue; fi
  ID="${TAG}-s${step}"
  scripts/gpu_guard.sh "$CLVLA_GPU"
  PORT=$("$CLVLA_SIM_PY" -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
  PYTHONPATH="$CLVLA_ROOT/scripts" XLA_PYTHON_CLIENT_MEM_FRACTION=.4 setsid scripts/py-policy -W ignore scripts/combined_serve.py \
    --kind student --adapter "$npz" --port "$PORT" > "$SEL/logs/server_s${step}.log" 2>&1 < /dev/null &
  SPID=$!
  ok=0; for _ in $(seq 1 300); do curl -sf "http://127.0.0.1:$PORT/healthz" >/dev/null && { ok=1; break; }; kill -0 "$SPID" 2>/dev/null || break; sleep 3; done
  if [ "$ok" != 1 ]; then echo "[teacher] server failed for $npz"; tail -20 "$SEL/logs/server_s${step}.log"; exit 1; fi
  PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 scripts/py-sim -W ignore scripts/mot/select_eval.py --port "$PORT" --policy-id "$ID" \
    --positions "$POS" --modes "${SELECT_MODES:-ode}" --reps "${SELECT_REPS:-2}" --out "$SEL/select.jsonl" >> "$SEL/logs/eval.log" 2>&1
  kill -TERM -- "-$SPID" 2>/dev/null || true; wait "$SPID" 2>/dev/null || true
done
scripts/py-policy scripts/mot/select_summary.py "$SEL/select.jsonl" | tee "$SEL/summary.txt"
echo "[teacher] DONE $RUN"
