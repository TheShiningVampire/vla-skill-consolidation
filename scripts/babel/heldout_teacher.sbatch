#!/usr/bin/env bash
# Held-out evaluation of one chosen MoT teacher checkpoint (run once, after selection on states 0-9 picked STEP):
# held-out starts of PROFILE (n25 default: demo_25..49; n10: demo_10..49), env seed 7, ODE then SDE (scripts/combined_eval.py; resumable).
#   RUN=outputs/specialists/<run> STEP=<step> sbatch scripts/babel/heldout_teacher.sbatch  (or via race_submit.sh)
#SBATCH --job-name=mot-heldout
#SBATCH --gres=gpu:1
#SBATCH --constraint=VRAM_48GB|VRAM_80GB|VRAM_96GB|VRAM_141GB
#SBATCH --cpus-per-task=8
#SBATCH --mem=60G
#SBATCH --time=6:00:00
#SBATCH --output=logs/%j.out
#SBATCH --signal=B:TERM@120
set -euo pipefail
source scripts/babel/race_claim.sh
export CLVLA_GPU="${CUDA_VISIBLE_DEVICES%%,*}" CLVLA_USE_GPU=1
source env.sh
: "${RUN:?set RUN}" "${STEP:?set STEP}"
NPZ=$(printf "%s/expert_npz/expert_%05d.npz" "$RUN" "$STEP")
[ -f "$NPZ" ] || { echo "[heldout] missing $NPZ"; exit 1; }
IDX=$((10#${RUN##*-t}))
TAG=$(basename "$RUN"); TAG=${TAG#*_}
echo "[heldout] host $(hostname) job ${SLURM_JOB_ID:-} gpu $CLVLA_GPU npz $NPZ idx $IDX commit $(git rev-parse --short HEAD)"
POS=$(scripts/py-policy -c "
import sys, yaml
m = yaml.safe_load(open('configs/task_manifest.yaml'))
rows = m['tasks'] if isinstance(m, dict) and 'tasks' in m else m
print(next(r['position'] for r in rows if int(r['libero_90_index']) == int(sys.argv[1])))" "$IDX")
OUT="$RUN/heldout"; mkdir -p "$OUT/logs"
scripts/gpu_guard.sh "$CLVLA_GPU"
PORT=$("$CLVLA_SIM_PY" -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
PYTHONPATH="$CLVLA_ROOT/scripts" XLA_PYTHON_CLIENT_MEM_FRACTION=.4 setsid scripts/py-policy -W ignore scripts/combined_serve.py \
  --kind student --adapter "$NPZ" --port "$PORT" > "$OUT/logs/server_s${STEP}.log" 2>&1 < /dev/null &
SPID=$!
trap 'kill -TERM -- "-$SPID" 2>/dev/null || true' EXIT
ok=0; for _ in $(seq 1 300); do curl -sf "http://127.0.0.1:$PORT/healthz" >/dev/null && { ok=1; break; }; kill -0 "$SPID" 2>/dev/null || break; sleep 3; done
[ "$ok" = 1 ] || { echo "[heldout] server failed"; tail -20 "$OUT/logs/server_s${STEP}.log"; exit 1; }
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 scripts/py-sim -W ignore scripts/combined_eval.py --port "$PORT" --policy-id "${TAG}-s${STEP}" \
  --positions "$POS" --modes "${MODES:-ode,sde}" --profile "${PROFILE:-n25}" --out "$OUT/heldout.jsonl" >> "$OUT/logs/eval.log" 2>&1
scripts/py-policy scripts/mot/select_summary.py "$OUT/heldout.jsonl" | tee "$OUT/summary.txt"
echo "[heldout] DONE $RUN s$STEP"
