# Handoff (Vinit's MoT part), 2026-11-29 00:45 EST

LATEST (2026-11-30 07:30 EST): seq5 distillation study done (notes/vinit/reports/seq5_report_final.md) and weight
merging done (docs/CL_MERGE_SEQ5_RESULTS.md): every merge <= 27/125 vs opd0 109/125. Merge code: src/clvla/mot_merge.py,
scripts/mot/merge_experts.py, scripts/babel/cl_merge_eval.sbatch (builds merges on node scratch, deletes after eval),
`merge_alpha` in cl_student_stage.py (merge-then-continue). Run worktrees need a `.libero` symlink too (a missing one
makes LIBERO prompt on stdin and the eval dies). See STATE.md CURRENT.

Branch with everything: `vinit/mot_opd` (contains `vinit/mot_experts`). Jobs launch from frozen worktrees
`.worktrees/run-<sha>` (copy .env, symlink outputs/logs/.libero, third_party/openpi -> ../../../third_party/openpi).
Always pass `--qos` explicitly; race katef vs preempt with `scripts/babel/race_submit.sh` (new race name each time).
Background waits in this harness expire silently: keep MAXS <= ~50 min and re-arm.

## 1. MoT teachers
- n25 (train demo_0..24): DONE, on HF private `Vinit/vla-skill-consolidation-mot-teachers` `n25/<task>/expert.npz` +
  `index_n25.json`. Held-out demo_25..49 ODE/SDE: t035 24/24, t063 25/24, t042 25/25, t003 25/25, t016 20/22 (of 25).
  Recipe `configs/training/mot_n25_sweep_lr2p5e-05.yaml` (lr 2.5e-5, 3000 steps, batch 32, EMA 0.99); step = best
  selection success on official init states 0-9 (40 ep), ties -> latest.
- n10 (train demo_0..9, held-out demo_10..49, 40 ep): config `configs/training/mot_n10_lr2p5e-05.yaml`.
  Chosen step / held-out ODE,SDE of 40: t035 s3000 40,40; t042 s2500 36,36; t003 s750 37,34; t016 s750 32,27;
  t063: selection done, being finished. `scripts/mot/finish_teachers.sh` (running in the old session; restartable:
  `PROFILE=n10 NAME=mot-n10-lr2p5e-05 FROZEN=.worktrees/run-0eb691b REPO=Vinit/vla-skill-consolidation-mot-teachers
  bash scripts/mot/finish_teachers.sh 35 63 42 3 16`) picks t063's step, runs held-out, deletes non-chosen npz, then
  uploads all five to `n10/` + `index_n10.json`. CHECK: `logs/` hf-upload job ok and hub sizes 1,720,399,674 B.
- Local teacher dirs keep only the chosen npz (Vinit approved deleting the rest and the train checkpoints).

## 2. Continual student (src/clvla/mot_student.py, scripts/mot/cl_student_stage.py, scripts/babel/cl_student_arm.sbatch)
- Arms: seqbc, er, opd (BC + velocity distillation to frozen teachers on current+replay), lwf (distil previous
  student on replay), opd0 (NEW, unit-tested, NOT smoke-tested: no stored frames; copies of current obs with an earlier
  task's instruction, target = that task's teacher). Config key `train.replay_batch` (optional) = extra replay/swap
  samples on top of batch_size (pilot used the old 1:1 split of 32).
- Pilot t035->t063 DONE: `docs/CL_MOT_PILOT2_RESULTS.md` (joint eval on one GPU type, `outputs/cl_mot/joint_pilot2`).
  P1 FAIL (seqbc forgets only 24->17), C1 FAIL (OPD-10 25 vs ER-10 24): 10 replay frames already remove forgetting.
  er-r10-s1/-s2 (jobs 11311675/79) were preempted and are still pending; they cannot change C1. Cancel them if GPUs
  are needed.
- Evaluation differs across GPU types (A6000 vs RTX PRO 6000): headline numbers must come from
  `scripts/babel/cl_joint_eval.sbatch` (one job, constraint VRAM_96GB).

## 3. Next (Vinit chose "5 tasks + OPD-0", 2026-11-28 evening)
1. Smoke-test opd0 (SMOKE=1 with a 2-task opd0 config) on a GPU.
2. Write 5-task configs `configs/cl_mot/seq5-<arm>.yaml`: sequence [35,63,42,3,16], init_npz = n25 t035 teacher,
   teachers = the 5 n25 teacher npz (outputs/specialists/*_mot-n25-sweep-lr2p5e-05-tXXX/expert_npz/*.npz),
   train: steps 2000, batch_size 32, replay_batch 16, lr 2.5e-5, warmup 150, decay 2.5e-6, EMA 0.99, save_interval 2000.
   Arms: seqbc, er-r{10,100,1000}, opd-r{10,100,1000}, lwf-r10, opd0.
3. Design note update + fresh-subagent critique (rule for GPU runs > 2 h), preregistration
   `docs/CL_MOT_SEQ5_PREREGISTRATION.json` BEFORE running (metrics: final SR, NBT, FWT; paired McNemar; margins >= 2/25
   averaged over tasks; OPD-0 vs seq-BC NBT as the new primary claim).
4. Launch 9 arms (~3-4 h each), then one joint eval per stage-final student on a single GPU type -> 5x5 matrices.
5. Weight-merging track (branch vinit/mot_weight_merging) not started: plan in notes/vinit/research_merge_opd.md.

## Disk
/data/user_data/vawale ~118 G free (00:10). Each student final npz 1.7 GB; 5-task arms ~7 GB each.
