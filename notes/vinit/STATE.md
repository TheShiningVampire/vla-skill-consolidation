# Vinit: MoT experts, weight merging, OPD (state as of 2026-11-27 23:59 EST)

## CURRENT (2026-11-30 07:30 EST): weight merging done
- All merge evals and both MTC runs COMPLETED (jobs 11335136/38/40/42/44, 11334710/12, 11335121/22; all RTX PRO 6000).
  Results docs/CL_MERGE_SEQ5_RESULTS.md, verdicts notes/vinit/reports/merge_seq5_verdicts.json (scripts/mot/merge_analyze.py).
- Final /125: TA avg 10, TIES 1, MagMax 12, MTC a=0.5 12, MTC a=1/k 27, base 1; opd0 109. M1a/M1b FAIL, M3 FAIL,
  M4 FAIL, M5 PASS (27 vs seqbc 0, plasticity 0), D1: 1/5-scaled single experts all <= 4/25 (dilution).
- Kept npz: outputs/cl_merge/20261130T0730Z_seq5-merge-{1,2}/npz/{ta-avg-k5,ties-k5}.npz; MTC runs keep trained+final
  per stage (~27 G). Disk 14 G free at 07:30.
- Possible next: frozen-interface experts then merge; merge + OPD repair; routing.

## Previous CURRENT (2026-11-30 02:35 EST): weight merging running (Vinit: "continue with weight merging, use GPUs")
- Code 111bc7d (run worktree .worktrees/run-111bc7d): src/clvla/mot_merge.py (TA, TIES, MagMax, interpolate),
  scripts/mot/merge_experts.py, scripts/babel/cl_merge_eval.sbatch, merge_alpha option in cl_student_stage.py (off by
  default). Design note notes/vinit/design-cl-merge-seq5.md (+ critique), prereg docs/CL_MERGE_SEQ5_PREREGISTRATION.json
  (+ amendment 1), both before any result.
- Base cache outputs/cl_merge/base_pi05_libero_expert.npz (19 leaves, stored fp32, sha e73d7909...). First merge-1 job
  11334714 failed on a stale lock left by the failed smoke 11334691; base extracted by hand inside 11334716, merge-1
  resubmitted as 11334954/55.
- Merge evals (VRAM_96GB, all 5 tasks, out outputs/cl_merge/20261130T0730Z_seq5-merge-{1..5}): merge-1 ta-avg k2-5
  (+ scale1.0-t35 check) 11334954/55; merge-2 ties k2-5 11334716 RUNNING; merge-3 magmax k2-5 11334718/19;
  merge-4 lam selection + ta-l0.4/0.6 11334720/21; merge-5 ta-l0.8/1.0, scale0.2 per task, scale0.0 floor 11334722/23.
- MTC training (NO_EVAL, 0.74 s/step on RTX PRO 6000): mtc-a0.5 11334710 (outputs/cl_mot/20261130T065945Z_seq5-mtc-a0.5),
  mtc-a1k 11334712 (20261130T070208Z_seq5-mtc-a1k). Health 02:25:46 -> 02:28:16: 1894 -> 2000 (stage 2 done) and
  1699 -> 1926 steps. Joint evals queued afterok: 11335121 (a0.5), 11335122 (a1k), lists in
  outputs/cl_mot_eval/20261130T0730Z_seq5-mtc-a*/list.txt (final k2-5 on all tasks, trained k2-5 on own task).
- First diagnostics (ties-k2): cos(tau_t035, tau_t063) = 0.083, sign conflicts 47% of coords, bf16-erased 2e-5.

## Previous CURRENT (2026-11-30 01:15 EST): seq5 study complete
- Primary joint eval 11329201 COMPLETED (06:05:49, 2625 rows). All joint evals done; analysis
  notes/vinit/reports/seq5_report_final.md (scripts/mot/seq5_analyze.py on outputs/cl_mot_eval/*/eval.jsonl).
- Oracle (each teacher on its own task, joint eval): t035 24, t063 24, t042 25, t003 25, t016 22; old-task oracle 98/100.
- Verdicts: P1 PASS (seqbc 0 <= 98-16), C2 PASS (opd0 79.3 vs seqbc 0, p=2.3e-72), C3 FAIL (opd0 - lwf0 = 6.0 < 8,
  p=0.043), S1-S4 PASS. Stage-5 numbers unchanged from the partial report.
- Terminology: our "OPD" = offline expert-guided distillation during BC (proposal Axis 2), not on-policy.
- Not done: weight merging (no branch, no runs), routing; docs/CL_MOT_SEQ5_RESULTS.md not yet written.
- Shared pages: results https://claude.ai/artifact/WgNZD4gHpWwvpxJnobKkYU, loss equations
  https://claude.ai/artifact/7ZyDJACVUY4Ky8nfzSSaHJ, replay buffer https://claude.ai/artifact/UuLRbwYPDatrj5imTAMV35.
- Open idea (untested): opd0 retains because swap samples stop the action expert from ignoring the instruction.
  Cheap check: velocity error to old teachers on real old-task frames across stages, seqbc vs opd0.

## Previous CURRENT (2026-11-29 03:30 EST)
- katef cap: at most 12 of our jobs on katef (Vinit, 02:50). Preempt unlimited.
- Running on katef (24 h, VRAM_96GB): seqbc 11318510 (stage 5 at 1905/2000), opd0 11318512 (stage 4 done, 3 stages),
  lwf0 11318514 (stage 4 at 1966); seqbc-s1 11319981 (48 GB Ada, stage 2 at 1297). Run dirs
  outputs/cl_mot/20261129T054341Z_seq5-seqbc, 20261129T054642Z_seq5-opd0, 20261129T060128Z_seq5-lwf0,
  20261129T074208Z_seq5-seqbc-s1.
- Resubmitted 02:20 (amendment_1, relaxed GPU type). katef+preempt race pairs: seqbc-s2 11319985/86, lwf0-s1 83/84,
  lwf0-s2 87/88, er-r10 89/90, opd0-s1 stages2-4 97/98 + stage5 99/11320000, opd0-s2 11320001/02 + 03/04.
  Preempt only (katef twins cancelled at 02:50): er-r100 11319992, er-r1000 94, lwf-r10 96, opd-r10 11320006 (+k5 08),
  opd-r100 10 (+12), opd-r1000 14 (+16). At 03:29 all preempt jobs pending (Priority).
- In-job ODE /25 so far: seqbc k4 = t003 25, t035/t042/t063 0 (complete forgetting). opd0 k3 = t035 19, t063 1,
  t042 24. lwf0 k3 = t035 22, t063 4, t042 25. Preliminary; headline numbers from the joint VRAM_96GB eval.
- Disk 104 G free at 03:29.
- 05:00: seed-0 seqbc/opd0/lwf0 COMPLETED. In-job stage-5 ODE /25 (t035 t063 t042 t003 | t016): seqbc 0 0 0 0 | 23;
  opd0 22 18 25 21 | 23; lwf0 16 6 25 25 | 19. Re-raced with katef twins (katef stays 12): opd-r10 11320971/72
  (+k5 preempt 73), opd-r100 11321540/41 (+k5 42), er-r100 11321543/44. Old ids 11320006/08/10/12, 11319992 cancelled
  while pending.
- 07:51: seqbc-s2 and lwf0-s1 COMPLETED. Stage-5 in-job /25 (t035 t063 t042 t003 | t016): seqbc-s2 0 0 0 0 | 23;
  lwf0-s1 18 12 17 25 | 19. Re-raced opd-r1000 11322937/38 (+k5 39), er-r1000 11322940/41 (old 11320014/16, 11319994
  cancelled while pending). Only lwf-r10 (11319996) is still preempt-only.
- 12:50: stage-5 in-job /25 (t035 t063 t042 t003 | t016): opd0-s2 24 15 21 16 | 21; opd-r10 18 17 7 10 | 22;
  er-r100 25 22 23 23 | 20; seqbc-s1 0 0 0 0 | 23; lwf0-s2 16 12 25 22 | 21. katef twins added for stage 5:
  opd-r10 11324854 (done), opd-r100 11325537, opd-r1000 11325538. Matrix eval jobs (VRAM_96GB, stage-1 anchor +
  stage 2-4 finals of the 10 finished runs; lists outputs/cl_mot_eval/lists/matrix_{1,2,3}.txt; out
  outputs/cl_mot_eval/20261129T1755Z_seq5-matrix-{1,2,3}): 11325829/30, 31/32, 33/34. Disk 30 G free; smoke outputs
  (42 G) await Vinit's OK to delete.
- 16:15: 13/16 runs done (in-job stage-5 old-task mean /25: seqbc 0/0/0, lwf0 18/18/18.75, opd0 21.5/19/19,
  er-r10 10.5, opd-r10 13, er-r100 23.25, er-r1000 23.75). Waiting: opd-r100, opd-r1000 stage 5 (>=80 GB, pending
  katef 11325537/38, preempt 11321542/11322939), lwf-r10 stage 5. Matrix jobs 4/5 (lists matrix_{4,5}.txt, out
  outputs/cl_mot_eval/20261129T2055Z_seq5-matrix-{4,5}): 11327794/95, 96/97. Smoke outputs deleted with Vinit's OK;
  61 G free.
- 17:45: lwf-r10 11319996 hit its 8 h limit in stage 5 (step 1297, 2.87 s/step on preempt); stage 5 re-raced
  11328720/22. opd-r100 done (in-job 22 23 23 24 | 23, old mean 23.0). opd-r1000 stage 5 running (11325538).
  Matrix 1+2 done; stage-1 anchor identical in both (t035 24/25, others 0; RTX PRO 6000). Primary joint eval queued
  (list outputs/cl_mot_eval/lists/primary.txt: stage1 + 16 finals + teachers t063/t042/t003/t016, all 5 tasks; out
  outputs/cl_mot_eval/20261129T2245Z_seq5-primary): 11329201/02, afterany on opd-r1000 and lwf-r10 stage 5.
- 19:10: ALL 16 TRAINING RUNS DONE. In-job stage-5: opd-r1000 24 25 25 24 | 21 (old mean 24.5); lwf-r10 18 7 7 11 | 23
  (10.75). Primary joint eval 11329201 RUNNING (started ~19:00, ~7 h). Matrix 3 done; 4/5 running.
- 21:05: matrix jobs 1-5 COMPLETED (all RTX PRO 6000; stage-1 anchor identical in all 6 joint jobs). In-job rows
  from non-RTX-PRO runs (x9-24 Ada, u9-28) differ per start from the joint eval (e.g. lwf-r10-k4 t042 13 vs 18), so
  only joint-eval numbers count. Analysis: scripts/mot/seq5_analyze.py (commit e47bba8). Retention is out of 100
  (sum of 4 old tasks); in-job preview: C2 PASS, C3 FAIL (+6.3, p 0.035), S1 PASS, S2 FAIL (+10, p 0.072), S3 PASS,
  S4 PASS. Primary 750/2625 rows at 21:00, ETA ~02:00.

## Previous CURRENT (2026-11-29 00:45 EST)
- n10 teachers DONE and on HF `n10/` + `index_n10.json` (5 x 1,720,399,674 B checked). Chosen step, held-out ODE/SDE
  of 40: t035 s3000 40/40; t063 s750 39/37; t042 s2500 36/36; t003 s750 37/34; t016 s750 32/27.
- 5-task study launched 00:45 from `.worktrees/run-aa9d4fd` (commit aa9d4fd; preregistration
  docs/CL_MOT_SEQ5_PREREGISTRATION.json committed aa9d4fd + 4b315f1 before any run; design note
  notes/vinit/design-cl-mot-seq5.md with critique). 16 runs, all on VRAM_96GB, race katef vs preempt, race names
  `s5-<arm>-1`, run dirs outputs/cl_mot/<ts>_seq5-<arm>. Job ids (katef/preempt): seqbc 11318510/11, opd0 12/13,
  lwf0 14/15, seqbc-s1 16/17, opd0-s1 18/19, lwf0-s1 20/21, seqbc-s2 22/23, opd0-s2 24/25, lwf0-s2 26/27,
  er-r10 28/29, opd-r10 30/31, er-r100 32/33, opd-r100 34/35, er-r1000 36/37, opd-r1000 38/39, lwf-r10 40/41
  (all 113185xx).
- Smoke: stages 2-4 OK for opd0 and opd-r10; stage 5 OOM on 48 GB (5 teachers) -> everything on 96 GB. Stage-5
  re-smoke on 96 GB: jobs 11318506/07 (opd0), 11318508/09 (opd-r10). lwf0 smoke stages 2-3 OK (11318331).
- New arm lwf0 (control for opd0; commit aa9d4fd). opd0 no longer loads the current task's teacher.
- Disk: ~132 G free before launch; 16 runs x 4 stages x 1.7 GB = 109 GB, plus smoke outputs (~25 GB in
  outputs/cl_mot_smoke, deletable with Vinit's OK). Watch it.
- Next: when runs finish, joint eval (cl_joint_eval.sbatch, VRAM_96GB): primary job = 16 stage-5 finals + stage 1 +
  5 teachers on own task, all 5 tasks; matrix jobs = stage 2-4 finals (all seed-0 arms + seed-1/2 primary runs), each
  with the stage-1 anchor. Then write docs/CL_MOT_SEQ5_RESULTS.md against the preregistration.

## Scope (decided with Vinit)
- MoT teacher = pi0.5 300M action expert (+ action projections, time MLP) fully fine-tuned per task from pi05_libero; Gemma 2B + SigLIP frozen. (LoRA teachers `teacher-n25-s500` also adapt Gemma 2B, so they are not MoT.)
- Tasks: Raoul's 5-task sequence t035 -> t063 -> t042 -> t003 -> t016, profile n25 (train demo_0..24, held-out demo_25..49).
- Teachers: retrain to convergence; checkpoint chosen by rollout success on training-demo starts (demo_0..24), never held-out. Existing `expert300m-*-s250` teachers are evaluated only as a baseline (t035: 11/24 held-out vs LoRA 24/25).
- 25 demos first; 10-demo variants afterwards if GPUs are free. Weights to Vinit's HF account, retrievable by path.
- GPUs: no `general` access. Race katef (katef_qos) against preempt (preempt_qos) with scripts/babel/race_submit.sh. Vinit's `sc-r*` jobs also use katef_qos (10-job cap per user).
- Branches: vinit/mot_experts (teachers), vinit/mot_weight_merging, vinit/mot_opd.

## Decisions (2026-11-28)
- Q11-Q18 accepted as recommended (see research_merge_opd.md, teacher_pipeline_audit.md).
- **Teachers.**
  - Our own, trained from pi05_libero. Raoul's weights are not used, not even as a baseline.
  - Hyperparameters checked against OpenPI, LeRobot and RETAIN.
  - An LR sweep on t035 first: 2.5e-5, 5e-5 and 1e-4 (the last as an overfit probe). All three use EMA 0.99, batch 32, 3000 steps, warmup 150, cosine to 10%, a save plus fp32 expert export every 250 steps, and no held-out validation loss.
  - Selection: ODE rollouts on official selection init states 0-9 × 2 noise draws per checkpoint.

## Running (code frozen at commit 494465c in .worktrees/run-494465c; jobs are submitted from there)
- Setup: done (job 11304426). Envs, pi05_libero, the 5 tasks' demos, unit tests and frozen hashes all OK.
- Data prep: done (job 11304441, 22:50, COMPLETED 0:0; "ALL LEROBOT DATASETS VERIFIED", 10 datasets).
- First sweep submission (209b9f6; jobs 11304448-53) died in 1-2 s: `find_run` under `pipefail` exits 2 when no run
  directory exists yet. Fixed in 494465c. Nothing was trained.
- 2026-11-28 00:45 EST, user decision: no LR sweep. All five teachers use lr 2.5e-5 (OpenPI default) with the same
  config, `configs/training/mot_n25_sweep_lr2p5e-05.yaml` (name kept so the recipe is byte-identical across tasks);
  the step count is chosen per teacher by the selection rollouts. Lost: no evidence on whether 5e-5 or 1e-4 is better.
  Cancelled 11304703-06 (5e-5, 1e-4) before they started.
- Teachers (race katef vs preempt). t035 from .worktrees/run-494465c; the rest from .worktrees/run-ff32201 with
  SELECT_STEPS="1000 2000 3000" (3 checkpoints x 20 selection episodes, to finish overnight). First submission of the
  four (11304861-68) failed in 2 s: the trainer lock in outputs/ allowed one training run across all nodes. Fixed in
  ff32201 (job-local CLVLA_TRAINING_LOCK_DIR).

  | Task | katef job | preempt job |
  |---|---|---|
  | t035 | 11304701 (running, babel-z9-16) | 11304702 (cancelled) |
  | t063 | 11304893 | 11304894 |
  | t042 | 11304895 | 11304896 |
  | t003 | 11304897 | 11304898 |
  | t016 | 11304899 | 11304900 |

- Health (EST, 2026-11-28): t063 9 -> 91 steps 00:50:48 -> 00:53:18; t042 16 -> 102 and t003 9 -> 97 steps
  00:54:51 -> 00:57:21; GPU 100%, 33.4 GB each. Student loader check: combined_serve --kind student loaded t035's
  expert_00250.npz and answered /healthz after 30 s (katef-cpu job 11304995).
- Disk: about 35 GB per teacher (14 GB latest train checkpoint + 12 x 1.7 GB npz); 221 GB free at 00:58.
  The 10-demo variants need the non-selected npz removed first (ask Vinit).
- 02:37 EST: t035 trained (loss mean 0.045 over the first 100 steps, 0.003 over the last 100; similar on all tasks).
  First selection rows (20 ep each, states 0-9 x 2 reps, ODE): s250 13/20, s500 20/20, s750 17/20, s1000 15/17 (partial).
  Possible overfitting with 25 demos, and episodes are cheap (~4 s), so every teacher gets a follow-up selection over
  ALL saved checkpoints with SELECT_REPS=4 (40 ep each; existing rows reused): jobs (katef/preempt)
  t035 11306035/36, t063 11306037/38, t042 11306039/40, t003 11306041/42, t016 11306043/44 (afterany on each
  training job; race names mot_n25_lr2p5e-05-tXXX-selall). t016 runs on an RTX 6000 Ada at ~4.1 s/step.
- 05:30 EST: all five trained (COMPLETED 0:0). Selection (40 ep per checkpoint, states 0-9, ODE) saturates:
  t035 s3000 40/40 (s500 and s1250 also 40/40; s250 23/40), t042 40/40 from s750 on, t003 s3000 40/40 (s1250, s2250
  also 40/40). The early t035 dip at 20 episodes was noise. Rule (fixed before held-out): highest selection success,
  ties to the latest step -> s3000 for t035, t042, t003. sel_t063 11306037 failed (server for s1250 died with an empty
  log after s250-s1000 ran); resubmitted as 11307479/80 (resumes). sel_t016 11306043 running.
- Held-out (n25 demo_25..49, ODE+SDE, from .worktrees/run-78a79e4): t035 11307482/83, t042 11307484/85,
  t003 11307486/87 (katef/preempt), all at s3000.
- Held-out at s3000 (25 starts each): t035 ODE 24/25, SDE 24/25; t042 25/25, 25/25; t003 25/25, 25/25.
- 13:20 EST: t063 selection 40/40 at s1500-s2500 and s3000 -> s3000; t016 39/40 at s500 and s2500 (s3000 36/40)
  -> s2500 (rule: ties to latest). Held-out for both queued: t063 11311315/16, t016 11311317/18; upload follows.
  (The overnight watcher timed out at its 2 h limit, so these were picked up late; they finished ~05:37-05:58.)
- 13:35 EST, Vinit's OK: deleted the 55 non-selected expert npz (88 G; list kept in the session scratchpad). Kept per
  teacher: the chosen npz (t016 s2500, others s3000) and the latest full train checkpoint (~14 G, step 3000).
  Non-selected checkpoints are NOT on HF; selection can no longer be re-run on them.
- 13:34 EST held-out: t063 s3000 ODE 25/25, SDE 24/25; t016 s2500 ODE 20/25, SDE 22/25. All five n25 teachers on HF
  (index_n25.json; 5 x expert.npz of 1,720,399,674 B checked on the hub, upload job 11311432).
- 13:50 EST, Vinit ("keep only the good teacher, delete the rest"): removed the n25 full train checkpoints (71 G).
  Each n25 run dir now holds only the chosen expert npz + logs/summaries. The teachers cannot be trained further from
  where they stopped.
- n10 teachers (Vinit, 13:45: "both in parallel" with the student trainer), from .worktrees/run-0eb691b:
  prep n10 (LeRobot conversion only; renders exist) 11311442/43; teachers t035 11311444/45, t063 11311446/47,
  t042 11311448/49, t003 11311450/51, t016 11311452/53 (afterany on prep; config mot_n10_lr2p5e-05.yaml, same recipe
  as n25; SELECT_REPS=4, all checkpoints). Held-out for n10 = demo_10..49 (PROFILE=n10 in heldout_teacher.sbatch).
- Replay sizes none/10/100/1000 (proposal) belong to the continual student runs, not to teachers.
- Disk 13:25 EST: 970 G used, 55 G free (95%).
- HF (private) Vinit/vla-skill-consolidation-mot-teachers: n25/{t035,t042,t003}/expert.npz (1,720,399,674 B each,
  sizes checked against the hub) + summaries + index_n25.json (katef-cpu job 11307545, 05:39 EST).
- After selection: scripts/babel/heldout_teacher.sbatch (RUN=..., STEP=...) once per chosen checkpoint.

- Earlier plan (superseded): LR sweep on t035, races katef vs preempt (race names `mot_n25_sweep_lr<LR>-t035-r2`):

  | LR | katef job | preempt job |
  |---|---|---|
  | 2.5e-5 | 11304701 | 11304702 |
  | 5e-5 | 11304703 | 11304704 |
  | 1e-4 | 11304705 | 11304706 |

  Health of 11304701 (lr 2.5e-5, babel-z9-16): 6 steps at 05:34:17Z, 94 steps at 05:36:49Z, 1.74 s/step, GPU 100%,
  33.4/97.9 GB. Loss 0.053 at step 0, 0.031 at step 93. About 1.5 h for 3000 steps, then selection rollouts.

  Outputs go to `outputs/specialists/*_mot-n25-sweep-lr*-t035/`, with `expert_npz/` and `selection/summary.txt`.

## Storage
- Code: this worktree; venvs, data, outputs: /data/user_data/vawale/vla-sc/ (outputs/ and logs/ are symlinks).

## Open questions
- Teacher step horizon / LR after the pipeline audit.
- Merging and OPD methods: pending the workflow.

## Continual MoT student (branch vinit/mot_opd), 2026-11-28 afternoon
- Code: src/clvla/mot_student.py (loss; arms seqbc/er/opd/lwf), scripts/mot/cl_student_stage.py, scripts/babel/
  cl_student_arm.sbatch, scripts/mot/matrix_summary.py; tests/unit/test_mot_student.py (8 pass; 230 unit total).
- Design note notes/vinit/design-cl-mot-student.md (+ critique section); preregistration
  docs/CL_MOT_PILOT2_PREREGISTRATION.json (revised after critique, before any run).
- Smoke 13:50 EST (commit 5868c40): opd-r100 and er-r10, 20 steps, COMPLETED 0:0, ~1.4 s/step.
- Pilot t035 -> t063, 12 arms from .worktrees/run-e3b04bf (katef/preempt race, names pilot2b-<arm>):
  seqbc 11311666/67, er-r10 68/69, opd-r10 70/71, lwf-r10 72/73, er-r10-s1 74/75, opd-r10-s1 76/77,
  er-r10-s2 78/79, opd-r10-s2 80/81, er-r100 82/83, opd-r100 84/85, er-r1000 86/87, opd-r1000 88/89 (all 113116xx).
  Outputs: outputs/cl_mot/<ts>_pilot2-<arm>/{stage1/eval.*, stage2/{history.jsonl, final.npz, eval.*}}.
- n10 teachers: prep n10 done; t035 11311444, t063 11311447 (preempt), t042 11311448 running; t003, t016 pending.
  A background loop deletes each n10 run's train checkpoints/ once its training is completed (disk: 192 G free at
  14:05 EST; n10 peak would otherwise be ~170 G).
- 18:20 EST: background waits had expired (I was idle 15:38-18:20). Disk was full (6.7 G free): the n10 checkpoint
  cleanup loop had hit its 2 h limit. Removed train checkpoints of completed n10 runs t035, t042, t016 (t003's at 15:51);
  t063 (still training) completed its step-2750 save after that and resumed; 61 G free at 18:24.
- Pilot in-job evaluations (secondary, mixed GPU types; t035 / t063 out of 25): seqbc 15/24 (stage-1 on the same A6000:
  22/0), er-r10 23/25, opd-r10 25/25, lwf-r10 25/24, opd-r10-s1 25/25, opd-r10-s2 25/24, er-r100 25/24, opd-r100 25/25,
  er-r1000 25/25, opd-r1000 24/25. er-r10-s1 and er-r10-s2 were preempted and are pending (preempt requeue).
- Joint evaluation (preregistered numbers, amendment 1): job 11314617 (katef, babel-z9-16, RTX PRO 6000) on stage1 +
  10 finished arms -> outputs/cl_mot/joint_pilot2/{eval.jsonl, eval.txt}; the two ER seeds get appended when done.
- n10 finisher: scripts/mot/finish_teachers.sh running in the session (picks step, held-out with PROFILE=n10, removes
  non-chosen npz, uploads n10/ to HF). t003 chose s750 (40/40); held-out job 11314638/39.
- 19:23 EST joint eval done -> docs/CL_MOT_PILOT2_RESULTS.md (P1 fail 24->17, C1 fail 25 vs 24, S1-S3 pass).
- Vinit chose "5 tasks + OPD-0". opd0 arm implemented (commit on vinit/mot_opd), unit tests pass, not smoke-tested.
- n10: t035 s3000, t042 s2500, t003 s750, t016 s750 held-out done; t063 being finished by finish_teachers.sh.
- 2026-11-29 00:20: session handed off (context limit). Read notes/vinit/HANDOFF.md first.

