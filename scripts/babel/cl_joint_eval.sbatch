#!/usr/bin/env bash
# Evaluate several students in ONE job on ONE GPU type (evaluation differs across GPU types), same held-out starts and
# noise seeds for all: scripts/combined_eval.py per student, rows appended to one jsonl (resumable), then a summary.
#   LIST=<file with lines "policy_id npz_path"> TASKS="35 63" OUT=<dir> sbatch scripts/babel/cl_joint_eval.sbatch
#   Optional: PROFILE (n25), EVAL_MODES (ode). A third column "35,63" restricts that line to those tasks.
#SBATCH --job-name=cl-joint-eval
#SBATCH --gres=gpu:1
#SBATCH --constraint=VRAM_96GB
#SBATCH --cpus-per-task=8
#SBATCH --mem=60G
#SBATCH --time=8:00:00
#SBATCH --output=logs/%j.out
#SBATCH --signal=B:TERM@120
set -euo pipefail
source scripts/babel/race_claim.sh
export CLVLA_GPU="${CUDA_VISIBLE_DEVICES%%,*}" CLVLA_USE_GPU=1
source env.sh
: "${LIST:?set LIST}" "${TASKS:?set TASKS}" "${OUT:?set OUT}"
mkdir -p "$OUT/logs"
echo "[joint] host $(hostname) job ${SLURM_JOB_ID:-} commit $(git rev-parse --short HEAD)"
nvidia-smi --query-gpu=name --format=csv,noheader | tee "$OUT/gpu.txt"
positions=()
for i in $TASKS; do positions+=("$(scripts/py-policy -c "
import sys, yaml
m = yaml.safe_load(open('configs/task_manifest.yaml'))
rows = m['tasks'] if isinstance(m, dict) and 'tasks' in m else m
print(next(r['position'] for r in rows if int(r['libero_90_index']) == int(sys.argv[1])))" "$i")"); done
P_ALL=$(IFS=,; echo "${positions[*]}")
while read -r -u 3 pid npz tasks; do
  [ -z "$pid" ] && continue
  P=$P_ALL
  if [ -n "${tasks:-}" ]; then
    pp=(); for i in ${tasks//,/ }; do pp+=("$(scripts/py-policy -c "
import sys, yaml
m = yaml.safe_load(open('configs/task_manifest.yaml'))
rows = m['tasks'] if isinstance(m, dict) and 'tasks' in m else m
print(next(r['position'] for r in rows if int(r['libero_90_index']) == int(sys.argv[1])))" "$i")"); done
    P=$(IFS=,; echo "${pp[*]}")
  fi
  [ -f "$npz" ] || { echo "[joint] missing $npz"; exit 1; }
  scripts/gpu_guard.sh "$CLVLA_GPU"
  PORT=$("$CLVLA_SIM_PY" -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
  PYTHONPATH="$CLVLA_ROOT/scripts" XLA_PYTHON_CLIENT_MEM_FRACTION=.4 setsid scripts/py-policy -W ignore scripts/combined_serve.py \
    --kind student --adapter "$npz" --port "$PORT" > "$OUT/logs/server_$pid.log" 2>&1 < /dev/null &
  SPID=$!
  ok=0; for _ in $(seq 1 300); do curl -sf "http://127.0.0.1:$PORT/healthz" >/dev/null && { ok=1; break; }; kill -0 "$SPID" 2>/dev/null || break; sleep 3; done
  if [ "$ok" != 1 ]; then echo "[joint] server failed for $pid"; tail -20 "$OUT/logs/server_$pid.log"; kill -TERM -- "-$SPID" 2>/dev/null || true; exit 1; fi
  PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 scripts/py-sim -W ignore scripts/combined_eval.py --port "$PORT" --policy-id "$pid" \
    --positions "$P" --modes "${EVAL_MODES:-ode}" --profile "${PROFILE:-n25}" --out "$OUT/eval.jsonl" >> "$OUT/logs/eval.log" 2>&1
  kill -TERM -- "-$SPID" 2>/dev/null || true; wait "$SPID" 2>/dev/null || true
  echo "[joint] done $pid"
done 3< "$LIST"
scripts/py-policy scripts/mot/matrix_summary.py "$OUT/eval.jsonl" | tee "$OUT/eval.txt"
echo "[joint] DONE $OUT"
