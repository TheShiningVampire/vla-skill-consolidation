# Sourced at the top of a job submitted by race_submit.sh. No-op when RACE_DIR is unset.
if [ -n "${RACE_DIR:-}" ]; then
  if mkdir "$RACE_DIR/claimed.d" 2>/dev/null; then
    echo "$SLURM_JOB_ID" > "$RACE_DIR/claimed"
    for j in $(cat "$RACE_DIR/jobs"); do [ "$j" != "$SLURM_JOB_ID" ] && scancel "$j" 2>/dev/null || true; done
    echo "[race] $SLURM_JOB_ID won $(basename "$RACE_DIR")"
  elif [ "$(cat "$RACE_DIR/claimed" 2>/dev/null)" != "$SLURM_JOB_ID" ]; then
    echo "[race] lost to $(cat "$RACE_DIR/claimed" 2>/dev/null); exiting"; exit 0
  fi
fi
