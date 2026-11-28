#!/usr/bin/env bash
# CPU setup on a SLURM cluster: build both uv envs, download the base pi05_libero checkpoint, the five continual-learning
# tasks' LIBERO-90 demos, and the existing teacher deltas (LoRA + expert300m-25demos-s250) for those tasks.
# Submit from the repository root:  sbatch scripts/babel/setup_cpu.sbatch
#SBATCH --job-name=vla-setup
#SBATCH --partition=katef-cpu
#SBATCH --qos=katef_cpu_qos
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=6:00:00
#SBATCH --output=logs/%j.out
set -euo pipefail
source scripts/babel/race_claim.sh
source env.sh
echo "[setup] host $(hostname) job ${SLURM_JOB_ID:-}"
# Venvs live on large storage: third_party/openpi/.venv and examples/libero/.venv are symlinks to them (made by hand).
# uv cannot create a venv through a dangling symlink, so create the targets first; uv sync then uses UV_PROJECT_ENVIRONMENT.
for v in "$OPENPI_DIR/.venv:3.11" "$OPENPI_DIR/examples/libero/.venv:3.8"; do
  link="${v%:*}"; py="${v##*:}"
  if [ -L "$link" ] && [ ! -x "$link/bin/python" ]; then uv venv --python "$py" "$(readlink "$link")"; fi
done
bash scripts/setup_envs.sh
scripts/py-policy -c "from openpi.shared import download; print(download.maybe_download('gs://openpi-assets/checkpoints/pi05_libero'))"
scripts/py-policy -c "
import json, os; from huggingface_hub import hf_hub_download as d
L = json.load(open('configs/dataset.lock.json')); repo = L['repo'].split('/datasets/')[1]
for n in ('KITCHEN_SCENE7_open_the_microwave', 'LIVING_ROOM_SCENE4_stack_the_left_bowl_on_the_right_bowl_and_place_them_in_the_tray', 'KITCHEN_SCENE9_put_the_frying_pan_under_the_cabinet_shelf', 'KITCHEN_SCENE10_put_the_butter_at_the_back_in_the_top_drawer_of_the_cabinet_and_close_it', 'KITCHEN_SCENE2_stack_the_black_bowl_at_the_front_on_the_black_bowl_in_the_middle'):
    print(d(repo, f'libero_90/{n}_demo.hdf5', repo_type='dataset', revision=L['revision'], local_dir=os.environ['LIBERO_DATA_ROOT']))"
scripts/py-policy scripts/fetch_cl_assets.py
scripts/py-policy -c "
from huggingface_hub import snapshot_download
p = snapshot_download('raoulb091602/vla-skill-consolidation', local_dir='.', allow_patterns=[f'outputs/teacher_deltas/expert300m-25demos-s250/t{i:03d}_*/*' for i in (35, 63, 42, 3, 16)] + ['checksums/*'])
print(p)"
sha256sum -c --ignore-missing checksums/vla-skill-consolidation_pkg3_teacher-deltas_20261102.SHA256SUMS | grep -v ': OK$' || true
scripts/py-policy -m pytest tests/unit -q
sha256sum -c tests/ogpo_port/frozen_task5_9.sha256
echo "[setup] ALL DONE"
# Next: the GPU data preparation, raced across katef and preempt (unset RACE_DIR so the child gets its own race).
[ -n "${SETUP_NEXT:-1}" ] && RACE_DIR= bash scripts/babel/race_submit.sh prepdata "katef:katef_qos preempt:preempt_qos" scripts/babel/prepare_data_gpu.sbatch
