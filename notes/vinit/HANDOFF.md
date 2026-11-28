# Handoff: MoT teachers (n25), 2026-11-28

## What exists
Five MoT teachers, one per task of the continual sequence t035 -> t063 -> t042 -> t003 -> t016. Each is the
pi05_libero action expert (gemma_300m) plus action_in/out_proj and time_mlp_in/out, fully fine-tuned from
pi05_libero with the VLM frozen, on demo_0..24 of the task (profile n25).

Recipe (all five identical): `configs/training/mot_n25_sweep_lr2p5e-05.yaml` (the name is a leftover of the dropped
LR sweep): lr 2.5e-5, warmup 150, cosine to 2.5e-6 over 3000 steps, batch 32 (~25 epochs), EMA 0.99, clip 1.0,
fp32 expert export every 250 steps. No held-out validation loss.

Checkpoint choice, fixed before any held-out run: highest success on selection states 0-9 (4 reps, 40 ODE episodes per
checkpoint), ties to the latest step.

| Task | Step | Selection (states 0-9) | Held-out demo_25..49 ODE | SDE |
|---|---|---|---|---|
| t035 | 3000 | 40/40 | 24/25 | 24/25 |
| t063 | 3000 | 40/40 | 25/25 | 24/25 |
| t042 | 3000 | 40/40 | 25/25 | 25/25 |
| t003 | 3000 | 40/40 | 25/25 | 25/25 |
| t016 | 2500 | 39/40 (s3000: 36/40) | 20/25 | 22/25 |

## Where
- Hugging Face (private): `Vinit/vla-skill-consolidation-mot-teachers`, `n25/<task>/expert.npz` + train spec,
  history, selection and held-out summaries; `index_n25.json` lists all teachers.
- Local: `outputs/specialists/20261128T*_mot-n25-sweep-lr2p5e-05-t0XX/` (the chosen expert npz only; other npz and the train
  checkpoints were deleted 2026-11-28 on Vinit's instruction), `selection/`, `heldout/`.
- Load one: `CLVLA_USE_GPU=1 scripts/py-policy scripts/combined_serve.py --kind student --adapter <expert.npz> --port P`.

## Scripts (branch vinit/mot_experts)
`scripts/babel/train_teacher.sbatch` (train + selection, resumable, race katef/preempt via `race_submit.sh`),
`scripts/babel/heldout_teacher.sbatch`, `scripts/mot/{select_eval,select_summary,upload_teachers}.py`.
Jobs are launched from frozen worktrees `.worktrees/run-<sha>` (the resume signature includes the commit).

## Known issues
- `run_metadata.json` has `code.project.commit = null` (git failed inside the job); the training commit is in the
  sbatch log and in `index_n25.json` (t035 494465c, others ff32201).
- One selection server died once with an empty log (t063, s1250); the resubmitted job completed. Not reproduced.
- Disk: ~35 GB per teacher, 55 GB free (95% used) on /data/user_data after five. The 10-demo variants need the non-selected
  expert npz deleted first (needs Vinit's OK).

## Next
Merging track (vinit/mot_weight_merging) and OPD track (vinit/mot_opd); plans in `notes/vinit/research_merge_opd.md`
and STATE.md decisions Q11-Q16.
