#!/usr/bin/env bash
# EGL re-render (256 px, pre-action aligned) + LeRobot conversion for the five continual-learning tasks, profile $PREP_PROFILE (default n25).
# Submit from the repository root after setup_cpu.sbatch:  sbatch scripts/babel/prepare_data_gpu.sbatch
#SBATCH --job-name=vla-prepdata
#SBATCH --partition=preempt
#SBATCH --requeue
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=8:00:00
#SBATCH --output=logs/%j.out
set -euo pipefail
source scripts/babel/race_claim.sh
# Preemptible: prepare_data_overnight.sh skips finished tasks; a requeue after preemption removes the interrupted
# task's *.partial files (they are only ever written by this job) and continues.
export CLVLA_GPU="${CUDA_VISIBLE_DEVICES%%,*}"   # the GPU SLURM gave us (env.sh keeps a caller value)
source env.sh
echo "[prep] host $(hostname) job ${SLURM_JOB_ID:-} gpus ${CUDA_VISIBLE_DEVICES:-}"
find "$CLVLA_PROCESSED_ROOT" -name "*.partial" -print -delete 2>/dev/null || true
nvidia-smi --query-gpu=name,memory.total --format=csv
CLVLA_PREP_IDX="35 63 42 3 16" CLVLA_SPLIT_PROFILE="${PREP_PROFILE:-n25}" bash scripts/prepare_data_overnight.sh
