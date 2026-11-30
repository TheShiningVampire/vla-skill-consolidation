#!/usr/bin/env bash
# One continual MoT-student arm: for each stage k = 2..K, train (scripts/mot/cl_student_stage.py) then evaluate the
# stage's final student on the held-out starts of every task seen so far plus the next one (success-matrix row k).
# Stage 1 is the config's init_npz (the t035 teacher); its row is evaluated once, before stage 2. Resumable: finished
# stages and finished episodes are skipped (an interrupted stage restarts from its beginning).
#   CFG=configs/cl_mot/<cfg>.yaml sbatch scripts/babel/cl_student_arm.sbatch   (or via race_submit.sh)
#   Optional: STAGES="2" (default: all), EVAL_MODES (ode), SMOKE=1 (tiny run into outputs/cl_mot_smoke, no eval),
#   NO_EVAL=1 (train only; evaluate later with cl_joint_eval.sbatch).
#SBATCH --job-name=cl-student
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
export CLVLA_TRAINING_LOCK_DIR="${SLURM_TMPDIR:-${TMPDIR:-/tmp}}/clvla-lock-${SLURM_JOB_ID:-$$}"
source env.sh
: "${CFG:?set CFG}"
NAME=$(scripts/py-policy -c "import yaml,sys; print(yaml.safe_load(open(sys.argv[1]))['name'])" "$CFG")
SEQ=$(scripts/py-policy -c "import yaml,sys; print(' '.join(str(x) for x in yaml.safe_load(open(sys.argv[1]))['sequence']))" "$CFG")
read -r -a SEQA <<<"$SEQ"; K=${#SEQA[@]}
ROOTDIR=outputs/cl_mot; [ "${SMOKE:-0}" = 1 ] && ROOTDIR=outputs/cl_mot_smoke
RUN=$({ ls -d "$ROOTDIR"/*_"$NAME" 2>/dev/null || true; } | sort | tail -1)
if [ -z "$RUN" ]; then RUN="$ROOTDIR/$(date -u +%Y%m%dT%H%M%SZ)_$NAME"; mkdir -p "$RUN"; cp "$CFG" "$RUN/config.yaml"; fi
cmp -s "$CFG" "$RUN/config.yaml" || { echo "[arm] $CFG differs from $RUN/config.yaml; refusing to continue"; exit 1; }
echo "[arm] host $(hostname) job ${SLURM_JOB_ID:-} gpu $CLVLA_GPU run $RUN commit $(git rev-parse --short HEAD)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
CFG_RUN="$RUN/config.yaml"
if [ "${SMOKE:-0}" = 1 ]; then
  CFG_RUN="$RUN/config.smoke.yaml"
  scripts/py-policy -c "
import yaml,sys; c=yaml.safe_load(open(sys.argv[1])); c['train'].update(steps=20, warmup_steps=2, save_interval=10)
yaml.safe_dump(c, open(sys.argv[2],'w'))" "$RUN/config.yaml" "$CFG_RUN"
fi

pos_of() { scripts/py-policy -c "
import sys, yaml
m = yaml.safe_load(open('configs/task_manifest.yaml'))
rows = m['tasks'] if isinstance(m, dict) and 'tasks' in m else m
print(next(r['position'] for r in rows if int(r['libero_90_index']) == int(sys.argv[1])))" "$1"; }

evaluate() {  # evaluate <npz> <policy-id> <out.jsonl> <task indices...>
  local npz=$1 pid=$2 out=$3; shift 3
  local positions=(); for i in "$@"; do positions+=("$(pos_of "$i")"); done
  local P; P=$(IFS=,; echo "${positions[*]}")
  mkdir -p "$(dirname "$out")/logs"
  scripts/gpu_guard.sh "$CLVLA_GPU"
  local PORT; PORT=$("$CLVLA_SIM_PY" -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
  PYTHONPATH="$CLVLA_ROOT/scripts" XLA_PYTHON_CLIENT_MEM_FRACTION=.4 setsid scripts/py-policy -W ignore scripts/combined_serve.py \
    --kind student --adapter "$npz" --port "$PORT" > "$(dirname "$out")/logs/server.log" 2>&1 < /dev/null &
  local SPID=$!
  local ok=0; for _ in $(seq 1 300); do curl -sf "http://127.0.0.1:$PORT/healthz" >/dev/null && { ok=1; break; }; kill -0 "$SPID" 2>/dev/null || break; sleep 3; done
  if [ "$ok" != 1 ]; then echo "[arm] server failed for $npz"; tail -20 "$(dirname "$out")/logs/server.log"; kill -TERM -- "-$SPID" 2>/dev/null || true; return 1; fi
  PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 scripts/py-sim -W ignore scripts/combined_eval.py --port "$PORT" --policy-id "$pid" \
    --positions "$P" --modes "${EVAL_MODES:-ode}" --profile "$(scripts/py-policy -c "import yaml,sys; print(yaml.safe_load(open(sys.argv[1]))['profile'])" "$CFG")" \
    --out "$out" >> "$(dirname "$out")/logs/eval.log" 2>&1 || { kill -TERM -- "-$SPID" 2>/dev/null || true; return 1; }
  kill -TERM -- "-$SPID" 2>/dev/null || true; wait "$SPID" 2>/dev/null || true
  scripts/py-policy scripts/mot/matrix_summary.py "$out" > "${out%.jsonl}.txt"
  cat "${out%.jsonl}.txt"
}

INIT=$(scripts/py-policy -c "import yaml,sys; print(yaml.safe_load(open(sys.argv[1]))['init_npz'])" "$CFG")
if [ "${SMOKE:-0}" != 1 ] && [ "${NO_EVAL:-0}" != 1 ] && [ ! -f "$RUN/stage1/eval.txt" ]; then
  evaluate "$INIT" "${NAME}-k1" "$RUN/stage1/eval.jsonl" "${SEQA[0]}" "${SEQA[1]}"
fi
for k in $(seq 2 "$K"); do
  if [ -n "${STAGES:-}" ] && ! grep -qw "$k" <<<"$STAGES"; then continue; fi
  scripts/py-policy scripts/mot/cl_student_stage.py --config "$CFG_RUN" --run "$RUN" --stage "$k"
  [ "${SMOKE:-0}" = 1 ] && continue
  [ "${NO_EVAL:-0}" = 1 ] && continue
  if [ ! -f "$RUN/stage$k/eval.txt" ]; then
    n=$(( k < K ? k + 1 : K ))
    evaluate "$RUN/stage$k/final.npz" "${NAME}-k$k" "$RUN/stage$k/eval.jsonl" "${SEQA[@]:0:$n}"
  fi
done
echo "[arm] DONE $RUN"
