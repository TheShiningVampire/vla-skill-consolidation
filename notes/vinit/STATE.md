# Vinit: MoT experts, weight merging, OPD (state as of 2026-11-27 23:59 EST)

## Scope (decided with Vinit)
- MoT teacher = pi0.5 300M action expert (+ action projections, time MLP) fully fine-tuned per task from pi05_libero; Gemma 2B + SigLIP frozen. (LoRA teachers `teacher-n25-s500` also adapt Gemma 2B, so they are not MoT.)
- Tasks: Raoul's 5-task sequence t035 -> t063 -> t042 -> t003 -> t016, profile n25 (train demo_0..24, held-out demo_25..49).
- Teachers: retrain to convergence; checkpoint chosen by rollout success on training-demo starts (demo_0..24), never held-out. Existing `expert300m-*-s250` teachers are evaluated only as a baseline (t035: 11/24 held-out vs LoRA 24/25).
- 25 demos first; 10-demo variants afterwards if GPUs are free. Weights to Vinit's HF account, retrievable by path.
- GPUs: no `general` access. Race katef (katef_qos) against preempt (preempt_qos) with scripts/babel/race_submit.sh. Vinit's `sc-r*` jobs also use katef_qos (10-job cap per user).
- Branches: vinit/mot_experts (teachers), vinit/mot_weight_merging, vinit/mot_opd.

## Running
- Setup race `setup`: jobs 11304388 (katef-cpu) / 11304389 (preempt cpu). On success it submits the data-prep race `prepdata`.
- Research workflow wf_aea76531-811 (merging + OPD-forgetting method choice), audit of teacher training pipeline.

## Storage
- Code: this worktree; venvs, data, outputs: /data/user_data/vawale/vla-sc/ (outputs/ and logs/ are symlinks).

## Open questions
- Teacher step horizon / LR after the pipeline audit.
- Merging and OPD methods: pending the workflow.
