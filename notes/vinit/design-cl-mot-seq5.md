# Design note: continual MoT student on 5 tasks (t035 -> t063 -> t042 -> t003 -> t016)

Follows the pilot (`docs/CL_MOT_PILOT2_RESULTS.md`): with one stage, seq-BC forgot only 7/25 and 10 replay frames
removed it, so nothing could be separated. Vinit chose (2026-11-28 evening) to scale to 5 tasks and add OPD-0.

## Claim tested
1. Forgetting accumulates over 4 stages without replay (seq-BC).
2. **Primary:** OPD-0 (velocity distillation from the frozen old-task teachers on current-task observations whose
   instruction is swapped to an old task; no stored old frames) retains old tasks better than seq-BC at the same
   new-task success.
3. Secondary: at replay budgets M = 10/100/1000 frames per old task, OPD (BC + teacher distillation on current and
   replay samples) vs ER (BC on both) vs LwF-10 (distil the previous student on replay).

## Acceptance test (one line)
Final student after stage 5: OPD-0 succeeds on at least 8 more of the 100 paired old-task starts (t035, t063, t042,
t003; 25 held-out starts each) than seq-BC averaged over 3 training seeds (and >= +4 in every seed), pooled one-sided
exact McNemar p < 0.05 over the 300 pairs, and mean t016 within 4/25 of seq-BC; attribution to the old teachers needs
OPD-0 >= LwF-0 + 8 as well (docs/CL_MOT_SEQ5_PREREGISTRATION.json, C2 and C3).

## Method (same code as the pilot; `src/clvla/mot_student.py`, `scripts/mot/cl_student_stage.py`)
- Student = pi05_libero, MoT expert trained (action expert `_1` leaves + action in/out projections + time MLP),
  SigLIP and Gemma frozen. Stage 1 = n25 MoT teacher t035. Each later stage: 2000 steps on the new task's train demos
  (demo_0..24), AdamW lr 2.5e-5, warmup 150, cosine to 2.5e-6, EMA 0.99; the final EMA weights start the next stage.
  No checkpoint selection.
- Batch: 32 current samples + 16 extra (replay for er/opd/lwf, prompt-swapped copies for opd0). Unlike the pilot's 1:1
  split, every arm sees the same 32 current samples per step as seq-BC (the pilot's deferred fix).
- Replay: the first M frames of a seeded permutation of each old task's train frames (nested sets). Sampled uniformly
  over all stored frames of all old tasks.
- OPD: current = BC + 1.0 x distil to the current task's teacher; replay = 1.0 x distil to that frame's task teacher.
- LwF: current = BC; replay = 1.0 x distil to the previous stage's student.
- OPD-0: current = BC; swapped = 1.0 x distil to the old task's teacher, input = the first 16 current observations of
  the batch with the tokenized instruction of an old task drawn uniformly. Stores only the old tasks' instructions
  and teachers (no frames, same memory as OPD-M minus the frames).
- LwF-0 (control, added after the critique): the same swapped inputs as OPD-0, target = the previous stage's student.
  At stage 2 OPD-0's only teacher (t035) IS the previous student, so OPD-0 and LwF-0 differ only from stage 3 on.
- Loss = mean over all 48 samples: with lam = 1 the 16 extra samples carry 1/3 of the gradient. Current-task samples
  per step equal seq-BC's (32); their loss share does not.
- OPD-0 does not load the current task's teacher (its distillation weight on current samples is 0).
- Teachers (n25, held-out ODE /25): t035 24, t063 25, t042 25, t003 25, t016 20.

## Controls and seeds
- seq-BC = forgetting baseline and the primary comparison for OPD-0 (neither stores frames).
- ER-M is the matched control for OPD-M (same frames, same batch layout).
- Oracle routing = each teacher on its own task, re-measured in the same evaluation job.
- Training seed 0 for every arm; seeds 1 and 2 also for seq-BC, OPD-0 and LwF-0 (primary claim). 16 runs.
- Oracle routing (the same stored teachers, picked by instruction) is reported next to OPD-0: OPD-0 is not "no memory".
- Evaluation paired: the same 25 held-out starts and noise seeds per task for every student, one job on one GPU type.

## What could make the signal redundant or confounded
- Forgetting may still be small after 4 stages (P1 fails): then nothing is separable and we report it. t003 is followed
  by one stage only; per-task losses are reported.
- Retention can drop because a task was never learned (not forgotten): R[j][j] is measured for the primary runs too.
- OPD-0's swapped inputs show the current task's scene with an old instruction; the old teacher's velocity there is
  off-distribution and may be meaningless, or may act like a generic "keep old behaviour" regulariser. A win could
  come from the regularisation (any fixed target) rather than old-task knowledge. Not fully controlled here; noted as
  a limitation (a control distilling the stage-1 student on swapped inputs, i.e. LwF-0, would separate these).
- The swapped half is a copy of current samples: OPD-0 sees 48 samples/step but only 32 distinct, seq-BC 32. Extra
  compute only, no extra data.
- In this setup old tasks are separable by instruction (different scenes); forgetting is interference in the shared
  expert, not confusion between instructions.
- 25 episodes per cell gives about +-4/25 per task; pooling 4 old tasks gives 100 paired starts per seed.
- Evaluation is not deterministic across GPU types (pilot amendment 1): all headline numbers from VRAM_96GB jobs, each
  job re-evaluating the stage-1 student and the teachers as anchors.
- t016's teacher is the weakest (20/25 held-out): distillation to it may cap plasticity on t016; ER and seq-BC learn
  t016 from demos only.

## Checkpoints to archive
Per arm per stage: `stage{k}/final.npz` (EMA fp32, 1.7 GB), `history.jsonl`, `replay_manifest.json`, `done.json`, in-job
eval rows. 16 runs x 4 stages x 1.7 GB = 109 GB (disk 132 GB free on 2026-11-29 00:20). Upload stage-5 finals of
the primary arms to HF after the analysis; intermediate stage finals deleted only with Vinit's OK.

## Cost
Per run 4 stages x ~1 h (2000 steps at ~1.4-1.8 s) + in-job evals ~1 h = ~5 h; 13 runs ~65 GPU-h, wall clock ~6 h
if 10+ GPUs start. Joint evals: primary job (13 finals + stage 1 + 5 teachers, 5 tasks) ~2.5 h; full matrix
(stages 2-4, seed 0 arms) ~5 h split over 2-3 VRAM_96GB jobs.

## Critique (fresh subagent, 2026-11-29) and what changed
- Must-fix: an OPD-0 win could be self-distillation, not old-task knowledge -> LwF-0 arm (3 seeds) and C3.
- Must-fix: "+8 in each of 3 seeds" had ~30% power at a true +10 -> mean +8 and >= +4 per seed, pooled McNemar.
- Must-fix: compare to oracle routing and ER-10 with memory counted -> S5 and memory reported.
- Should-fix: matrix (R[j][j]) for the seed-1/2 primary runs; P1 on the seed mean with per-task breakdown; the
  1/3-2/3 loss share stated; current-task teacher dropped for OPD-0; GPU per run logged.
- Checked as correct: teacher slots, LwF source, nested replay, prompt swap (pi05 has discrete_state_input False, so
  the prompt carries only the instruction).

## Smoke (2026-11-29, commit 2b771c8)
SMOKE=1 (20 steps per stage, all 4 stages) for seq5-opd0 and seq5-opd-r10 (5 teachers + replay, the largest memory)
on a 48 GB GPU: jobs 11318177/79 and 11318180/81.
