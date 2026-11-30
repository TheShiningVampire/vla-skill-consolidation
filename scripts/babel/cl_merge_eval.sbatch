#!/usr/bin/env bash
# Build merged MoT experts (scripts/mot/merge_experts.py) and evaluate them in ONE job on ONE GPU type, like
# cl_joint_eval.sbatch. Each merged npz is written to node-local scratch, its manifest (sha256, diagnostics) to
# $OUT/merges/<pid>.json, and it is deleted after its evaluation unless its pid is listed in KEEP (then copied to
# $OUT/npz/). Merges are deterministic CPU fp32 ops, so a deleted npz is rebuilt from its manifest.
#   CFG=configs/cl_merge/seq5-merge.yaml BASE=<base cache npz> LIST=<file: "pid spec [comma task indices]"> OUT=<dir>
#   TASKS="35 63 42 3 16" sbatch scripts/babel/cl_merge_eval.sbatch
#   Optional: SELECT_LIST=<same format>: selection rollouts (official init states 0-9, scripts/mot/select_eval.py,
#   REPS default 1) into $OUT/select.jsonl, run before LIST. KEEP="pid1 pid2". PROFILE (n25), EVAL_MODES (ode).
#SBATCH --job-name=cl-merge-eval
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
: "${CFG:?set CFG}" "${BASE:?set BASE}" "${LIST:?set LIST}" "${TASKS:?set TASKS}" "${OUT:?set OUT}"
mkdir -p "$OUT/logs" "$OUT/merges" "$OUT/npz"
mkdir -p "/scratch/${USER}" 2>/dev/null || true
SCR=$(mktemp -d "/scratch/${USER}/merge-${SLURM_JOB_ID:-$$}-XXXX" 2>/dev/null || mktemp -d "${TMPDIR:-/tmp}/merge-XXXX")
trap 'rm -rf "$SCR"' EXIT
echo "[merge-eval] host $(hostname) job ${SLURM_JOB_ID:-} commit $(git rev-parse --short HEAD) scratch $SCR"
nvidia-smi --query-gpu=name --format=csv,noheader | tee "$OUT/gpu.txt"
if [ ! -f "$BASE" ]; then  # first job extracts the base expert leaves; others wait for it
  if mkdir "$BASE.lock.d" 2>/dev/null; then
    trap 'rmdir "$BASE.lock.d" 2>/dev/null; rm -rf "$SCR"' EXIT
    scripts/py-policy scripts/mot/merge_experts.py --config "$CFG" --base-cache "$BASE" --extract-base
    rmdir "$BASE.lock.d"; trap 'rm -rf "$SCR"' EXIT
  else
    for _ in $(seq 1 120); do [ -f "$BASE" ] && [ ! -d "$BASE.lock.d" ] && break; sleep 10; done
  fi
fi
[ -f "$BASE" ] || { echo "[merge-eval] no base cache $BASE"; exit 1; }

pos_of() { scripts/py-policy -c "
import sys, yaml
m = yaml.safe_load(open('configs/task_manifest.yaml'))
rows = m['tasks'] if isinstance(m, dict) and 'tasks' in m else m
print(next(r['position'] for r in rows if int(r['libero_90_index']) == int(sys.argv[1])))" "$1"; }

run_list() {  # run_list <list> <heldout|select>
  local list=$1 kind=$2
  while read -r -u 3 pid spec tasks; do
    [ -z "$pid" ] && continue
    local done_flag="$OUT/merges/.$kind.$pid.done"
    [ -f "$done_flag" ] && { echo "[merge-eval] skip $kind $pid (done)"; continue; }
    local ts; ts=${tasks:-$TASKS}; ts=${ts//,/ }
    local positions=(); for i in $ts; do positions+=("$(pos_of "$i")"); done
    local P; P=$(IFS=,; echo "${positions[*]}")
    local npz="$SCR/$pid.npz"
    if [ -f "$OUT/npz/$pid.npz" ]; then npz="$OUT/npz/$pid.npz"; else
      scripts/py-policy scripts/mot/merge_experts.py --config "$CFG" --base-cache "$BASE" --spec "$spec" \
        --out "$npz" --manifest "$OUT/merges/$pid.json" | tee -a "$OUT/logs/merge.log"
    fi
    scripts/gpu_guard.sh "$CLVLA_GPU"
    local PORT; PORT=$("$CLVLA_SIM_PY" -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
    PYTHONPATH="$CLVLA_ROOT/scripts" XLA_PYTHON_CLIENT_MEM_FRACTION=.4 setsid scripts/py-policy -W ignore scripts/combined_serve.py \
      --kind student --adapter "$npz" --port "$PORT" > "$OUT/logs/server_$pid.log" 2>&1 < /dev/null &
    local SPID=$!
    local ok=0; for _ in $(seq 1 300); do curl -sf "http://127.0.0.1:$PORT/healthz" >/dev/null && { ok=1; break; }; kill -0 "$SPID" 2>/dev/null || break; sleep 3; done
    if [ "$ok" != 1 ]; then echo "[merge-eval] server failed for $pid"; tail -20 "$OUT/logs/server_$pid.log"; kill -TERM -- "-$SPID" 2>/dev/null || true; exit 1; fi
    if [ "$kind" = select ]; then
      PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 scripts/py-sim -W ignore scripts/mot/select_eval.py --port "$PORT" --policy-id "$pid" \
        --positions "$P" --modes "${EVAL_MODES:-ode}" --reps "${REPS:-1}" --out "$OUT/select.jsonl" >> "$OUT/logs/select.log" 2>&1
    else
      PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 scripts/py-sim -W ignore scripts/combined_eval.py --port "$PORT" --policy-id "$pid" \
        --positions "$P" --modes "${EVAL_MODES:-ode}" --profile "${PROFILE:-n25}" --out "$OUT/eval.jsonl" >> "$OUT/logs/eval.log" 2>&1
    fi
    kill -TERM -- "-$SPID" 2>/dev/null || true; wait "$SPID" 2>/dev/null || true
    if [ "$npz" = "$SCR/$pid.npz" ]; then
      if [[ " ${KEEP:-} " == *" $pid "* ]]; then cp "$npz" "$OUT/npz/.$pid.partial" && mv "$OUT/npz/.$pid.partial" "$OUT/npz/$pid.npz"; fi
      rm -f "$npz"
    fi
    touch "$done_flag"
    echo "[merge-eval] done $kind $pid"
  done 3< "$list"
}

[ -n "${SELECT_LIST:-}" ] && run_list "$SELECT_LIST" select
run_list "$LIST" heldout
scripts/py-policy scripts/mot/matrix_summary.py "$OUT/eval.jsonl" | tee "$OUT/eval.txt"
echo "[merge-eval] DONE $OUT"
