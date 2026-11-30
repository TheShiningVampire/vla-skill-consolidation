# Design note: weight merging of MoT experts on the 5-task sequence (2026-11-30, 02:10 EST)

## Claim tested
Proposal Axis 2, second integration method. Can the five per-task MoT experts (n25 teachers, all fine-tuned from
pi05_libero) be combined into ONE action expert by weight merging, with no data and no training, and how does that
compare with offline expert-guided distillation (OPD-0 seed 0: 86/100 retention, 23/25 new task; 79.3/100 mean of 3 seeds)?
A second, trained arm (merge-then-continue) tests merging inside the sequential protocol.

## Acceptance test (one line)
ta-avg-k5 or ties-k5 reaches >= 72/125 total held-out successes (60% of the 120/125 oracle) with every task >= 8/25.

## Arms (all fixed hyperparameters, chosen before any result; code: src/clvla/mot_merge.py, scripts/mot/merge_experts.py)
tau_i = theta_i - theta_0 over the expert leaves (Gemma-300M `_1` blocks, action in/out projections, time MLP),
theta_0 = pi05_libero's stored expert leaves (what the teachers' fp32 masters started from). Merge in fp32 on CPU;
serving casts to bf16 like every teacher and student so far.

| Arm | Rule | Models evaluated |
|---|---|---|
| TA average (parallel continual) | theta_0 + (1/k) sum_{i<=k} tau_i | k = 2..5 |
| TIES | top 20% of each tau by magnitude (global over leaves), sign election, disjoint mean, lam 1 | k = 2..5 |
| MagMax | per-coordinate max-magnitude tau over the sequential seqbc checkpoints 1..k (seed-0 seq5-seqbc run), lam 1 | k = 2..5 |
| TA lam sweep | theta_0 + lam sum tau_i, lam in {0.4, 0.6, 0.8, 1.0}, k = 5 | 4 |
| lam selection | selection rollouts (official init states 0-9, 1 rep, ODE, scripts/mot/select_eval.py) for lam in {0.2..1.0}; lam* = highest total, ties -> smaller lam | report held-out of lam* |
| Dilution diagnostic | theta_0 + 0.2 tau_i for each task, evaluated on its own task only | 5 |
| Merge-then-continue a=0.5 (training) | seqbc recipe (2000 steps/stage, same optimizer); after stage k: final = 0.5 init + 0.5 trained EMA; next stage starts from final | k = 2..5 |
| Merge-then-continue a=1/k (training) | same, alpha = 1/k (running average of the fine-tuned models) | k = 2..5 |

Every model is evaluated on all 5 tasks (held-out demo_25..49 starts, ODE, 25 per task), on VRAM_96GB (RTX PRO 6000),
the GPU type of the seq5 joint eval, so rows k = 2..5 give the 5x5 success matrix; row 1 is the t035 teacher
(joint eval: 24 on t035, 0 elsewhere).

## Controls and seeds
- Reference numbers from the seq5 joint eval (same starts, same noise seeds, same GPU type): oracle per task
  24/24/25/25/22; seqbc 0/100 retention; opd0 79.3/100 (3 seeds); er-r1000 99/100.
- Merges are deterministic (no seed). MTC arms: training seed 0 only (time); a single seed is a stated limitation.
- Smoke check of the pipeline: scale1.0-t35 (= the t035 teacher rebuilt as theta_0 + tau) must match the teacher's
  t035 score (24/25) within 2.

## What could make the signal redundant or confounded
- Dilution: a 1/5 average shrinks each tau 5x. The dilution diagnostic separates "too small" from "interference".
- bf16 serving may erase small merged deltas; each manifest reports the bf16-erased fraction.
- The lam sweep is also evaluated on held-out starts; only lam* (chosen on selection states) counts as a tuned result,
  the rest is a reported curve.
- MagMax depends on the seqbc checkpoints, which forget completely; its task vectors are not independent experts.
- Parallel merging stores all 5 experts (same memory as OPD-0's teachers) but needs no data and no task id.
- GPU-type nondeterminism: all evaluations on one type; the smoke check repeats a known number.

## Checkpoints to archive
- Merged npz are rebuilt deterministically from their manifests (sha256 recorded) and deleted after evaluation, except
  ta-avg-k5 and ties-k5 (kept). Disk: 50 G free at 02:00.
- MTC runs keep stage{k}/trained.npz and final.npz (2 x 4 x 1.7 GB).

## Cost and timing
Evaluation ~20 min per model on all 5 tasks. 12 + 4 + 5 small + 8 MTC models ~= 9 GPU-hours, split over 5-6 jobs.
MTC training ~4 x 50 min per arm. If GPUs are free, results by ~09:00 EST.

## Critique (fresh subagent, 02:40 EST) and changes made before any result
- MTC arms train with NO_EVAL=1 (any GPU); stage{k}/final.npz (k=2..5) are then evaluated on all 5 tasks with
  cl_joint_eval.sbatch on VRAM_96GB, and stage{k}/trained.npz (before interpolation) on its own task only
  (separates "never learned task k" from "learned it, then the merge diluted it"). cl_joint_eval gained an optional
  per-line task column (default unchanged).
- Added the floor control scale0.0 (= theta_0 through the npz serving path) on all 5 tasks; needed to read FAIL <= 15
  and D1.
- At k=2 both MTC arms use alpha=0.5 with the same seed and init: stage 2 is a training-nondeterminism replicate,
  not two models (7 distinct MTC models).
- M3-M5 against seqbc (0/100) reduce to ">= 16/100"; added M6: mtc-a0.5-k5 vs ta-avg-k5 (exact McNemar on old-task
  episodes, descriptive).
- M1a and M1b are reported separately (two chances to pass, stated).
- sbatch fixes: /scratch/$USER created, base-lock removed on failure, exact KEEP match, list read on fd 3.
- Disk: ~48 G free; MTC keeps trained+final (27 G) + 2 kept merges + base (5 G). Watched; trained.npz of
  stages 2-4 may be deleted after their evaluation if space runs low (asks Vinit first).
