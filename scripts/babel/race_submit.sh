#!/usr/bin/env bash
# Submit one sbatch script to several partition:qos pairs at once; the first copy to start claims the race and cancels
# the others (all are the submitter's own jobs). The job script must call `source scripts/babel/race_claim.sh` first.
#   bash scripts/babel/race_submit.sh <name> "katef:katef_qos preempt:preempt_qos" <script.sbatch> [extra sbatch args...]
# Prints the job ids. A requeued winner (preempt) re-enters the claim and keeps it. Race state: logs/race/<name>/.
set -euo pipefail
name=$1; pairs=$2; script=$3; shift 3
dir="logs/race/$name"; mkdir -p "$dir"
[ -e "$dir/claimed" ] && { echo "race $name already claimed by $(cat "$dir/claimed")" >&2; exit 1; }
: > "$dir/jobs"
for pq in $pairs; do
  p=${pq%%:*}; q=${pq#*:}; extra=()
  [ "$p" = preempt ] && extra+=(--requeue)
  id=$(RACE_DIR="$dir" sbatch --parsable --export=ALL,RACE_DIR="$dir" -p "$p" --qos="$q" "${extra[@]}" "$@" "$script")
  echo "$id" >> "$dir/jobs"; echo "$id $p $q"
done
