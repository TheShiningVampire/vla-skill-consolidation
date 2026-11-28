# Design note: continual MoT student (seq-BC, ER, OPD during BC, LwF), pilot t035 -> t063

## Claim tested
Offline velocity distillation from frozen per-task MoT teachers (OPD during BC, proposal Axis 2) retains old skills
better than experience replay at a small replay budget, without blocking the new task.

## Acceptance test (one line)
`pilot2-opd-r10` keeps t035 at least 4/25 higher than `pilot2-er-r10` after training on t063, with t063 within 4/25 of
seq-BC (docs/CL_MOT_PILOT2_PREREGISTRATION.json, C1 and S3).

## Method
- Student = pi05_libero with its MoT expert (action expert `_1` leaves + action in/out projections + time MLP) trained;
  SigLIP and Gemma 2B frozen. Stage 1 = the n25 MoT teacher t035 (24/25 held-out).
- One loss (src/clvla/mot_student.py), per-sample weights: BC to eps - a (OpenPI compute_loss, all dims) and velocity
  MSE to a frozen expert's v at the same (x_t, t) (dims 0-6). The prefix KV cache is computed once and shared by the
  student and every teacher. Unit test: BC-only equals OpenPI compute_loss for the same rng; self-distillation = 0;
  gradients reach only expert leaves.
- Arms: seqbc (no replay), ER-M and OPD-M with M = 10/100/1000 frames of t035 train demos (1:1 batches).
- Stage 2: 2000 steps, batch 32, lr 2.5e-5 cosine, EMA 0.99; final EMA weights evaluated, no selection.

## Controls and seeds
- seq-BC is the forgetting baseline; ER at the same M and batch layout is the matched control for OPD.
- Oracle routing (each teacher on its own task) = 24/25 and 25/25, already measured.
- One training seed (0) for the pilot; replay frames fixed by seed; evaluation paired (same held-out starts and noise
  seeds in every arm), 25 episodes per cell, Wilson intervals.

## What could make the signal redundant or confounded
- ER at M >= 100 may already show no forgetting (2603.03818 reports near-zero forgetting with ~2% replay); C1 is
  therefore at M = 10, where replay is scarce.
- OPD uses more memory than ER (it keeps the frozen teachers). Reported with the results; an LwF arm (distill from the
  previous student, constant memory) is added in the 5-task run. In this pilot LwF's replay target equals the t035
  teacher, so it would only differ from OPD in the current-task term.
- OPD's current-task term also distils from teacher t063, so better plasticity could come from that and not from the
  replay term; the per-term losses are logged, and S3 checks plasticity.
- 25 episodes per cell gives about +-4/25 resolution; hence the 4/25 margin in C1.
- The 1:1 batch layout halves the current-task samples of replay arms relative to seq-BC (same number of updates).

## Checkpoints to archive
Per arm: `stage2/final.npz` (EMA fp32, 1.7 GB), `stage2/history.jsonl`, `replay_manifest.json`, eval rows and
summaries. Intermediate exports every 500 steps are kept only until the pilot is read, then deleted (with Vinit's OK).

## Cost
Per arm ~1.2 h training (2000 steps x ~2 s) + ~10 min evaluation (50 episodes). 7 arms ~ 10 GPU-hours.

## Critique (fresh subagent, 2026-11-28) and what changed
- Must-fix: distillation was averaged over 7 dims but BC over 32, so lam=1 weighed distillation ~4.6x more. Fixed:
  distillation sums the 7 dims and divides by 32 (unit test: same per-dim error gives the same loss either way).
- Added pilot2-lwf-r10 (replay distillation only) to attribute an OPD win.
- C1 now needs +4 in each of 3 training seeds (er-r10, opd-r10 at seeds 0-2) and a pooled exact McNemar p < 0.05.
- Forgetting is measured against each arm's own stage-1 row (also a determinism check).
- Replay sets are nested (first M of one permutation).
- Logged separately: BC and distillation on current vs replay samples (a broken replay data path would show up as
  replay BC far above current BC).
- Deferred to the 5-task run: 32 current + 16 replay per batch for replay arms; grouping samples by teacher.
- Not adopted: running seq-BC alone first to check P1 (it would delay the pilot by ~1.5 h; GPU time is available).
- Smoke (20 steps, SMOKE=1, commit 5868c40): opd-r100 and er-r10 COMPLETED 0:0, ~1.4 s/step on RTX 6000 Ada / L40S.
