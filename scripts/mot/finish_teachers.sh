#!/usr/bin/env bash
# Finish teachers of one profile after their train+selection jobs end: pick the step (highest selection success, ties to
# the latest step), drop the train checkpoint, run held-out evaluation (heldout_teacher.sbatch, katef/preempt race),
# delete the non-chosen expert npz, upload the chosen one (scripts/mot/upload_teachers.py). Run from the repo root,
# on the cluster front node (submits jobs; the upload runs as a katef-cpu job).
#   PROFILE=n10 NAME=mot-n10-lr2p5e-05 FROZEN=.worktrees/run-<sha> REPO=<hf repo> bash scripts/mot/finish_teachers.sh 35 63 42 3 16
set -uo pipefail
: "${PROFILE:?}" "${NAME:?}" "${FROZEN:?}" "${REPO:?}"
declare -A state
pick() {  # pick <selection/summary.json> -> step
  python3 - "$1" <<'PY'
import json, sys
rows = json.load(open(sys.argv[1]))
best = max(rows, key=lambda r: (r["success"] / r["episodes"], int(r["policy_id"].rsplit("-s", 1)[1])))
print(int(best["policy_id"].rsplit("-s", 1)[1]))
PY
}
while :; do
  left=0
  for i in "$@"; do
    t=$(printf t%03d "$i"); s=${state[$t]:-train}
    R=$(ls -d outputs/specialists/*_"$NAME"-"$t" 2>/dev/null | tail -1)
    case $s in
      train)
        left=1
        [ -n "$R" ] && [ -f "$R/selection/summary.json" ] || continue
        if [ -f "$R/chosen_step" ]; then state[$t]=heldout; continue; fi  # restart: already chosen and submitted
        squeue -h -u "$USER" -o "%j" | grep -qx "n10_$t" && continue  # selection job still running
        [ -d "$R/checkpoints" ] && rm -r "$R/checkpoints" && echo "$(date +%H:%M) $t removed train checkpoints"
        step=$(pick "$R/selection/summary.json"); echo "$step" > "$R/chosen_step"
        echo "$(date +%H:%M) $t chosen step $step"; cat "$R/selection/summary.txt"
        (cd "$FROZEN" && RUN="$R" STEP="$step" PROFILE="$PROFILE" bash scripts/babel/race_submit.sh "heldout-$NAME-$t-s$step" \
          "katef:katef_qos preempt:preempt_qos" scripts/babel/heldout_teacher.sbatch --job-name="heldout_${PROFILE}_$t" --time=2:00:00)
        state[$t]=heldout ;;
      heldout)
        left=1
        [ -f "$R/heldout/summary.txt" ] || continue
        step=$(cat "$R/chosen_step"); echo "$(date +%H:%M) $t held-out:"; cat "$R/heldout/summary.txt"
        for f in "$R"/expert_npz/expert_*.npz; do [ "$f" = "$(printf "%s/expert_npz/expert_%05d.npz" "$R" "$step")" ] || rm "$f"; done
        echo "$(date +%H:%M) $t removed non-chosen npz"
        state[$t]=done ;;
    esac
  done
  [ "$left" = 0 ] && break
  sleep 120
done
ARGS=()
for i in "$@"; do t=$(printf t%03d "$i"); R=$(ls -d outputs/specialists/*_"$NAME"-"$t" | tail -1); ARGS+=("$R:$(cat "$R/chosen_step"):$(git -C "$FROZEN" rev-parse --short HEAD)"); done
J=$(sbatch --parsable -p katef-cpu --qos=katef_cpu_qos --cpus-per-task=2 --mem=16G --time=2:00:00 --job-name=hf-upload \
  --output=logs/%j.out --wrap="cd $PWD && scripts/py-policy scripts/mot/upload_teachers.py --repo $REPO --profile $PROFILE ${ARGS[*]}")
echo "upload job $J"; while squeue -h -j "$J" | grep -q .; do sleep 30; done; sacct -j "$J" -X -n -o State,ExitCode,Elapsed
echo "ALL DONE"
