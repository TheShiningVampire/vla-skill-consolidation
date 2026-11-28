# Method research: weight merging and OPD without forgetting (workflow output, 2026-11-28)

Raw output of an 8-agent research workflow (literature + codebase audit -> synthesis -> adversarial critique) per track. Paper claims marked unverified in the text were not checked against the papers. Decisions taken from this are recorded in STATE.md.

## Synthesis
REC: Start with parallel continual merging, because it needs no new training. The five existing expert300m-25demos-s250 experts each give a task vector tau_i = theta_i - theta_0. After task k, merge tau_1..tau_k and evaluate on every task seen so far. Use two merge rules with hyperparameters fixed before running: Task Arithmetic as a plain average (lambda = 1/k, arXiv 2212.04089) and TIES (top-20% trim, sign election, lambda = 1, arXiv 2306.01708). The stronger follow-up is a sequential run. Each task fine-tunes from the previous model, and that same run gives three arms: the sequential-BC baseline (no merge), MagMax (per-parameter max-magnitude merge of the sequential task vectors, arXiv 2407.06322) and RETAIN-style merge-then-continue (Yadav et al. arXiv 2512.08333). This order matters because the 2-task merge check costs only evaluation. If it lands near 0/25, which MergeVLA arXiv 2511.18810 found for full-parameter VLA merges, that is reportable and points to sequential init. Before any of this, confirm the experts are good enough to be worth merging. The only documented expert result is t035 at 11/24 held-out (LoRA teacher: 24/25).

- 1. Parallel continual Task Arithmetic (average) + TIES over the existing experts 
  how: tau_i = theta_expert_i - theta_0 over the is_trainable_full leaves: the action expert's _1 modules plus action_in/out_proj and time_mlp_in/out. TA: theta = theta_0 + lambda * sum(tau_i), with the average (lambda = 1/k) as the main setting. TIES: per tau, keep the top 20% of entries by magnitude; elect a sign per parameter from the summed signed magnitude; average only the entries that agree with it; add with lambda = 1. A pure pytree / numpy operation on CPU, a few minutes per merge. 
  CL: At step k in {1..5} (order t035, t063, t042, t003, t016), build merge(tau_1..tau_k) and evaluate it on all 5 tasks (ODE, n = 25 held-out demo_25..49 initial states, fixed seeds). That gives a 5x5 success matrix R[k, j]. Final SR = mean_j R[5, j]. NBT = mean over j < 5 of (R[j, j] - R[5, j]). FWT is about 0 by construction (every expert starts from theta_0); report R[k, j] for j > k as zero-shot transfer. All task vectors are stored, so this is exact continual merging with O(k) storage. 
  cost: No training. Merging: about 8.6 GB host RAM for 5 fp32 task vectors (stream one leaf at a time if needed), minutes on CPU. Eval: 15 merged checkpoints per method (k = 1..5, each tested on its k seen tasks; the unseen-task cells are cheap extras) x 25 episodes. Roughly 1-2 GPU-days for both methods. Reuses existing serving and eval code. 
  risk: (a) Expert quality is unknown for t063, t042, t003 and t016; t035 is only 11/24 held-out, so the merge ceiling is low and noisy at n = 25. (b) MergeVLA (2511.18810) reports 0% LIBERO for full-parameter TA merges, attributing it to action-expert self-attention spreading task-specific differences. PolicyWeave (2609.33125) blames task-specific changes to the action interface (in/out projections). Our experts change exactly those parts. (c) The average dilutes each tau by 1/k; with 5 large full fine-tunes this may land near theta_0 (base: 0-3/25). (d) A low FWT is guaranteed, which weakens the continual-learning story unless option 2 is also run.

- 2. Sequential fine-tuning with merging: sequential BC baseline + MagMax + merge-then-continue (RETAIN/TIME) 
  how: Sequential BC: task k fine-tunes the full action expert for 250 steps (same recipe as the experts) starting from the task k-1 checkpoint. MagMax: tau_k = theta_k - theta_0 from the sequential checkpoints; merged = theta_0 + lambda * per-coordinate max-|.| over tau_1..tau_k (lambda = 1, or 0.5 as in the paper), kept as a running max so only 2 weight sets are needed. Merge-then-continue: theta~_k = (1 - alpha) * theta~_{k-1} + alpha * theta_ft,k, and task k+1 starts from theta~_k (alpha fixed, e.g. 0.5). TIME (2412.06712) reports that the init scheme and deployment scheme matter more than the merge operator; MagMax reports sequential init +3.3 points over independent init. 
  CL: The same 5x5 success matrix after each task. Three arms: (i) seqBC: the raw sequential checkpoint, which is the required sequential-finetune baseline; (ii) seqBC + MagMax merge; (iii) merge-then-continue. Unlike option 1 this is a true continual protocol, so FWT (R[k-1, k] vs base, and R[k, k] vs the independent expert) and KT can be measured. Optional ER 1:1 arm: the same driver mixes train demos of earlier tasks into each batch, using the replay budgets 10/100/1000. 
  cost: 5 x 250-step trainings per training arm (seqBC and merge-then-continue; the MagMax arm reuses the seqBC checkpoints). Each is under an hour on one GPU going by the existing expert runs (timing not checked). Plus the same eval budget as option 1 per arm. Needs one new trainer option, --init-params (load the action-expert leaves from a merged npz instead of base pi05_libero/params). It must be off by default and come with a unit test that the default path is unchanged. 
  risk: Depends on task order; errors compound. The experts are no longer the shared OPD teachers unless the OPD arm also adopts the sequential checkpoints. For MagMax, the max-magnitude selection on full fine-tunes (not small deltas) is untested. RETAIN's continual evidence is only 2 DROID tasks with pi0, so retention of multiple skills is unproven.

- 3. Fisher-weighted merging (shares statistics with the EWC baseline) 
  how: Diagonal Fisher proxy F_k = E[g^2] of the flow-matching velocity loss (Pi0.compute_loss) at expert theta_k. Use batch-1 gradients on about 1-2k frames from train demos demo_0..24, with 2-4 (noise, t) draws per frame. Normalise each F_k by its mean. Merge: theta = sum_k F_k theta_k / sum_k F_k, with an epsilon floor from the base Fisher. 
  CL: Parallel, like option 1 (merge the experts seen so far after each task). It can also be applied to the sequential checkpoints. The F_k are also the EWC penalty for the proposal's EWC baseline, so one computation serves two arms. 
  cost: About 1 GPU-hour per task for the Fisher pass (estimate), 1.7 GB per Fisher. Needs a new script built on nnx.split with is_trainable_full. No frozen modules involved. 
  risk: MSE velocity loss is not a log-likelihood, so this is a Gauss-Newton / squared-gradient proxy. Per-task scale mismatch can let one task dominate. Gains over a plain average are often small in the merging literature.

- 4. OPCM (orthogonal projection continual merging) 
  how: Per linear layer: take the SVD of the current merged tau, keep the top-r directions covering 50% of the singular-value mass, project the incoming tau_t onto their orthogonal complement, add it, and rescale by an adaptive lambda_t of about sqrt(t). Biases and norms are averaged. Data-free, O(|theta|) memory. 
  CL: A drop-in replacement for the merge rule in option 1 (parallel). It is designed for the on-the-fly sequence setting, where task vectors are not stored. 
  cost: One SVD per einsum weight per task on CPU or GPU, cheap at Gemma-300M widths. Reference code: github.com/tanganke/opcm (PyTorch; porting needed). The Gemma einsum tensors (q/kv/attn_vec are 3-D) must be reshaped to 2-D for the SVD; that reshape is a design choice. 
  risk: Only shown on CLIP ViT classification. Best accuracy at 8/14/20 tasks but not best BWT at 14/20. With 5 tasks the gain over TIES may be within n = 25 noise.

- 5. Merge-friendly experts: retrain the experts with a shared, frozen action interface 
  how: Retrain all 5 experts with action_in_proj, action_out_proj and time_mlp_in/out frozen at base, so only the Gemma-300M _1 blocks move. Then apply options 1-4. Motivated by PolicyWeave's finding that freezing the action interface raises the average of 4 static merges from 17.0% to 52.8%. 
  CL: Same as option 1 or 2. Use it as a mitigation arm if the 2-task check fails. 
  cost: 5 x 250-step trainings plus the evals. Needs a new freeze mode in build_train_config: a new mode name, the default unchanged. 
  risk: The experts change, so they are no longer the OPD teachers, and expert success may drop. PolicyWeave used GR00T + LoRA, so it may not transfer.

- 6. RegMean / RegMean++ (deprioritised) 
  how: Per linear layer, a closed-form least-squares merge using each task's input Gram matrices X^T X. 
  CL: The Gram matrices accumulate across tasks. 
  cost: Needs activation capture inside third_party/openpi gemma.py. That file is not editable; capture would need nnx interception or a wrapper. Gram matrices for the MLP inputs are large. 
  risk: Engineering time is too high for a 1-month project.

FIRST: Step 0, expert quality, at 1 GPU for about half a day. Serve each of the 5 expert300m-25demos-s250 experts (combined_serve.py --kind teacher_delta) and evaluate them ODE on held-out demo_25..49 (n = 25). Keep going only if at least 4 of 5 experts reach 12/25 or more. If they do not, the experts are too weak: retrain them with more steps, choosing the step count from rollouts on train-demo starts, not held-out val loss.

Step 1, the decisive 2-task merge, at no training and about 1 GPU-day of eval. Free CPU diagnostics first: the norm of each tau_i over all leaves and per group (blocks vs action interface), the cosine between tau_t035 and tau_t063, and the fraction of sign conflicts.

Then build four checkpoints from t035 + t063: TA average (lambda = 0.5), TA sum (lambda = 1), TIES (p = 20%, lambda = 1), and a TA average that keeps the action interface at base (a diagnostic only). Evaluate each on t035 and t063 held-out, n = 25 each.

Preregister these thresholds in docs/CL_MERGE_PREREGISTRATION.json before looking at results:
- PASS: some fixed-hyperparameter merge reaches at least 60% of each expert's own success on both tasks AND at least base + 8/25 on both.
- FAIL: both tasks at 3/25 or below for every merge, matching MergeVLA. Then the main line switches to sequential init (option 2) and shared-interface experts (option 5).
- Anything in between: weak. Report it, and run option 2 anyway.

Only fixed hyperparameters count toward PASS. If lambda selection is wanted, use rollouts from training starts demo_0..24 with new noise seeds, never held-out starts or the reserved seeds.
IMPL: Build on these existing pieces:
- scripts/opd_lora_student.py: is_trainable_full / is_expert, which define the exact leaf set; the initial_full base loader; build_student_model. scripts/combined_serve.py --kind student --adapter <npz> already serves a full-expert npz, provided its keys equal exactly {k : is_trainable_full(k)}, with '/' replaced by '__', in fp32.
- load_delta_teacher, plus leaf_sha.json / delta.npz from scripts/opd_export_teacher_delta.py. delta.npz stores ABSOLUTE teacher values (about 1.72 GB each), not differences.
- scripts/combined_eval.py for the evals.
- src/clvla/openpi_training.py (build_train_config, StrictCheckpointWeightLoader, which currently always loads base pi05_libero/params) for the sequential arm.

New code:
1. scripts/merge_experts.py. Methods: avg, ta, ties, magmax, fisher, later opcm. It writes merged.npz plus a manifest.json (teacher sha256s, method, hyperparameters, base hash) into a new timestamped run directory under outputs/cl_merge/. It asserts that delta_keys contain no VLM leaf and fills unmoved leaves with tau = 0. Check whether theta_0 for the tau computation is the fp32 or the bf16 base, so that tau is not dominated by bf16 rounding.
2. scripts/cl_merge_run.py plus configs/cl_merge*.yaml, each with its own name:. A driver that runs k = 1..5, writes the success matrix and computes NBT / FWT / final SR. It must refuse to resume if the config hash changed, like cl_opd_run.py.
3. scripts/tau_diagnostics.py: norms, cosines, sign conflicts, and the same split into action interface vs blocks.
4. For option 2: a --init-params option in the training path, off by default, with a unit test showing that with it off the loaded params are bitwise identical to today's.
5. For option 3: scripts/fisher_diag.py on train demos only (plan['datasets']['train'], never 'val'). Reuse its output for the EWC baseline.

Unit tests in tests/unit for the TIES, MagMax and average arithmetic on toy pytrees. None of this touches the frozen OGPO modules or third_party/openpi. Run sha256sum -c tests/ogpo_port/frozen_task5_9.sha256 before any launch.

Flagged, could not verify:
- held-out success of the t063, t042, t003 and t016 experts (only t035 is documented, at 11/24);
- whether the outputs/ teacher deltas are present on this machine (outputs/ in this worktree is empty);
- the DOP arXiv id, CARVE (no preprint), and RETAIN's LIBERO alpha;
- the 250-step expert budget was chosen on held-out val loss (demo_25..49), a pre-existing breach to disclose in the report.
OPEN: ['Main result: parallel merging of the existing experts (option 1, no training, no forward transfer) or the sequential protocol (option 2, which gives real FWT and KT and also produces the required sequential-BC baseline). Recommendation: parallel as the first result, sequential as the second, if both fit the budget.', "If Step 0 shows the expert300m-25demos-s250 experts are weak (t035 is 11/24 vs the LoRA teacher's 24/25), retrain them with more steps chosen on train-demo rollouts? That costs about 5 GPU-hours plus evals, but every merge (and the OPD arm) is capped by expert quality.", 'Should the action interface (action_in/out_proj, time MLP) be frozen in retrained experts so they can be merged? If yes, the experts differ from the current OPD teachers, so decide whether the OPD arm switches teachers too, to keep the MoT experts shared across merge and OPD.', 'How to set hyperparameters: fixed a priori (lambda = 1/k for the average, p = 20% / lambda = 1 for TIES, alpha = 0.5) or chosen by rollouts from train-demo starts with new seeds. Held-out demo_25..49 and the reserved seeds are not allowed.', 'Whether to report a per-task final-head variant (keeping action_out_proj per task). It needs a task id at test time, which makes it routing rather than merging and belongs to the routing arm, not this track.', 'Eval mode and size: ODE only at n = 25 per task (cheap but noisy: about ±0.2 CI at p = 0.5), or add SDE and/or 2 seeds for the final k = 5 checkpoints.', 'Whether to disclose and/or redo the expert step-count selection that used held-out val loss.']
## Synthesis
REC: Use offline multi-teacher velocity distillation as the first OPD method. It works like LwF/DER moved into velocity space. Train the student's action expert on the current task's demos. On a stored replay set of old-task observations (budgets of 10, 100 or 1000 transitions per prior task), regress its velocity onto each frozen MoT teacher's detached velocity at shared noisy actions and timesteps (x_t, t). Draw fresh (ε, t) at every step.

Because teachers and student share the frozen Gemma-2B/SigLIP prefix, the KV cache is computed once and every teacher query is just a 300M-expert forward pass. The objective has no backpropagation through the sampler and no LoRA prefix mismatch. It matches the proposal's definition of OPD exactly.

The stronger follow-up is to add DAgger-style on-policy states with detached targets, as in 2610.21522 and 2611.12286, plus a velocity anchor to the previous student. This replaces the teammate's pathwise path-KL rather than patching it.

- 1. Offline multi-teacher velocity OPD on demos + replay (first method) 
  how: Per stage k, the loss is L = L_new + λ_old · Σ_{j<k} L_old,j.
- L_new = E||v_θ(x_t,t,o) − sg[v_{T_k}(x_t,t,o)]||² on task-k train demos (demo_0..24), using OpenPI's convention: x_t = t·ε + (1−t)·a, t ~ Beta(1.5,1).
- Option: mix in plain BC (target ε−a) with weight β. Pure teacher targets have lower variance, because v_T approximates the conditional mean of ε−a.
- L_old,j is the same MSE against frozen teacher T_j on stored observations of task j, with fresh ε and t every step. The action a for x_t comes from the stored demo chunk or from the teacher's own ODE sample (ablation).
- Mask the loss to the 7 real action dimensions. Optionally mask to the 5 executed horizon rows.
- Run the frozen prefix once per observation, then the student expert and the k teacher experts on the same KV cache. 
  CL: Order: t035 → t063 → t042 → t003 → t016, profile n25.
- Stage 1 student = MoT teacher t035 (identical architecture), or BC on t035 for equal footing.
- Each stage uses a fixed number of updates (e.g. 2-3k, batch 32, lr 1e-5 to 3e-5, warmup and cosine). No checkpoint selection on held-out data; the final step of each stage is the checkpoint.
- Replay budgets of 10, 100 and 1000 transitions per prior task, drawn only from train demos with a fixed seed. λ_old = 1, with a 1:1 new:old sample ratio to match ER.
- After each stage, evaluate every task on held-out demo_25..49 starts (25 episodes each) to build the 5×5 success matrix. Report final SR, NBT, FWT (task k evaluated before its stage) and KT.
- Arms:
  (a) sequential fine-tune (BC on task k only, same steps, lr and params): the forgetting baseline;
  (b) ER 1:1 with raw-action BC on the same buffers;
  (c) OPD-offline at each budget;
  (d) EWC with a diagonal Fisher of the flow loss on about 1k train samples;
  (e) task-arithmetic or base-interpolation merge of the 5 MoT experts (zero training);
  (f) joint multi-task BC as the upper bound;
  (g) teachers as the per-task oracle.
- Seeds: 2 training seeds for (a), (b) and (c) at budget 100 at minimum.
- Preregister thresholds in docs/ as a JSON before running. 
  cost: Training: one prefix forward plus (k+1) expert forwards plus one expert backward per sample, so roughly the cost of an expert-only BC step plus about 20-60% per extra teacher (estimate, not measured). Expected under 2 h per stage on one 48-96 GB GPU, so about 6-10 h per 5-task arm.

Evaluation dominates: a full 5×5 matrix is 625 episodes per arm. Parallelise sim workers with scripts/combined_eval.py. About 12 arms × (~8 h training + eval) fits in 1 month if 2-3 jobs run concurrently.

Memory: 5 experts × ~0.6 GB in bf16 is negligible. 
  risk: - No correction for the student's own state distribution, so errors compound at states the student visits. 2610.21522 reports on-policy states beat action-loss OPD by 6-10 pts (abstract only, unverified).
- At 10 transitions, overfitting to the stored observations is possible.
- Liu et al. 2603.03818 find ER at 1000 samples already gives NBT ≈ 0 for π0. OPD may tie ER at large budgets; the expected win is at 10-100 transitions. This is a hypothesis.
- With the VLM frozen, sequential FT may forget little. If seq-FT NBT is small, the whole comparison loses its signal: check this first.
- Keeping k frozen experts grows memory linearly. That is fine here (the proposal assumes MoT experts are retained), but it must be stated.

- 2. Follow-up: on-policy velocity OPD with detached targets + previous-student anchor (DAgger-style) 
  how: Periodically roll out the current student in LIBERO from train-demo init states of the current task and, for old tasks, of the replayed tasks.
- Store the visited observations, plus the student's intermediate ODE/SDE states x_k at each solver node with stop-gradient.
- Loss: MSE between v_θ(x_k, s_k, o) and sg[v_{T_task}(x_k, s_k, o)], with uniform weights over solver nodes and no differentiation through the chain. This is exactly the 'direct' component (obj_det) the current trainer already logs.
- Mix 50/50 with the offline loss of option 1.
- Add an anchor λ_ref·||v_θ − sg[v_{θ_{k−1}}]||² on new-task states at shared (x_t, t). This is the analogue of VLA-MOPD's reference term (abstract: 3.0 vs 13.2 pt retention drop) and of RL's Razor's KL(base‖new). Under an SDE with fixed σ it is a Girsanov path-KL proxy; for the 10-step ODE it is only a heuristic. 
  CL: Same 5-task protocol, budgets and evaluation as option 1.
- Run only at the budget where option 1 is weakest (likely 10), plus 100.
- Ablations: (i) on-policy states without the anchor; (ii) the anchor alone added to option 1; (iii) the teammate's pathwise path-KL at the same compute as the historical comparison point, reusing existing runs and not rerunning.
- Rollout starts use train-demo inits only. Never use held-out starts or reserved seeds 12000-12007, 13000-13007 or 15000. 
  cost: Rollouts add roughly 3-10× the cost of offline training, dominated by simulation (estimate).
- Keep the on-policy refresh sparse, e.g. 20 episodes every 250 updates.
- The anchor costs one extra expert forward pass on the stored copy of θ_{k−1}.
- Expect about 1.5-3× option 1's wall clock per arm. 
  risk: - Teachers are queried at off-distribution states where they may be wrong (open question A in docs/cl_opd/README.md). Gate on-policy data by teacher confidence, or only use states from rollouts that succeed.
- Gripper-toggle regions still give sharp teacher fields, but without chain backprop the gradient is bounded by ||Δv||·||∂v_θ/∂θ||.
- The anchor can slow plasticity on t063-style tasks, so λ_ref needs a 2-3-point sweep, tuned on train-demo action error only.
- More engineering: it reuses opd_lora_collect.py and the buffer, but needs a new loss path.

- 3. Merge-then-distill (bridges the two halves of our part: MoT merging and OPD) 
  how: Initialise the student for stage k from a merge of the previous student, or of experts T_1..T_k: task arithmetic θ_base + α·Σ τ_j, or TIES-style. Then run a short option-1 OPD repair phase on the replay budget.
- The zero-training merge is itself the merging baseline.
- Precondition holds: all MoT experts share the base init (2512.08333 supports base interpolation). 
  CL: Same 5-task protocol.
- Report 'merge only' and 'merge + N OPD updates' with N ∈ {200, 1000} at budgets 10 and 100.
- Select α on train-demo action MSE only, never on held-out success. 
  cost: Merging is free. The repair phase is a fraction of option 1's cost. 
  risk: - Merging 5 fully fine-tuned 300M experts may interfere badly, especially t063/t042 (unverified).
- With continual replacement of the student, the merge coefficients for later tasks are ad hoc.
- If merging alone is already good, OPD's added value shrinks. That is still a valid result.

- 4. Parameter-anchoring baselines (EWC, SAMBAR) - baselines only, not main methods 
  how: EWC: a diagonal Fisher from squared per-sample flow-loss gradients on about 1k train samples per finished task, giving a quadratic penalty λ·Σ F(θ−θ*)².
- SAMBAR: method-of-multipliers dual ascent on parameter drift. Reimplement it and label it as unofficial. 
  CL: Replay-free arms in the same protocol. λ is tuned on one 2-task pilot using train data only. 
  cost: Cheap: one Fisher pass per task, plus an elementwise penalty. 
  risk: - EWC barely helps π0 (2603.03818: NBT 0.608 vs 0.696).
- SAMBAR's details come from the abstract only; its code was not checked.

- 5. Teammate's pathwise path-KL OPD (scripts/opd_lora_train.py) - deprioritise; cite as a negative result 
  how: - Reverse path-KL with gradients through the student's own SDE chain (src/clvla/ogpo/pi05_pathwise_kl.py, frozen).
- Step weights ≈2/s_k put about 34% on the last step.
- Uses LoRA teachers with a VLM LoRA, so their prefix differs from the student's frozen prefix.
- clip_by_global_norm(1.0) always fires at gradient norms of 1e3-6e4, and a fresh AdamW is created each task. 
  CL: Keep the existing full and t063-no-replay runs as historical comparison points only. Do not extend them. 
  cost: Highest: rollouts, per-trajectory 10-step chain backprop and the gradient-clipping machinery. 
  risk: The identified failure mode is structural, so per-trajectory clipping (origin/aws-clip-pilot) treats only the symptom.
- The (J_S − J_T)·dx/dθ term produces single-trajectory spikes.
- Replay halves the effective Adam step on the new task.
- The teacher and student prefixes mismatch.
- The trust region only checks current-task observations.

FIRST: Run a two-task pilot on t035 → t063, the pair where the existing implementation collapsed. Start from MoT teacher t035 as the stage-1 student.

Step 0: confirm the expert300m MoT teachers exist for all 5 tasks and record their held-out success.

Arms at the same update budget (e.g. 2000 updates, batch 32, lr 2e-5 with cosine decay, 1 training seed):
- (a) sequential BC on t063;
- (b) ER 1:1 with 100 t035 transitions;
- (c) offline velocity OPD with the same 100 transitions.

Evaluate t035 and t063 on held-out demo_25..49 (25 episodes each).

Preregistered thresholds, written down before the run:
- Precondition (P1): seq-FT forgets, i.e. t035 drops by at least 8/25 from the stage-1 score. If it does not, forgetting with a frozen VLM is too weak for this comparison and the project story shifts toward 'pretrained VLA + frozen VLM resists forgetting' (consistent with 2603.03818). Stop and rethink the budgets, e.g. go to 10 transitions or use longer stages.
- Success (S1): OPD-100 keeps t035 ≥ 20/25 AND reaches t063 ≥ (MoT teacher t063 score − 4)/25.
- Stability (S2): the max/median per-batch gradient-norm ratio stays ≤ 20 across training. Log the gradient norm before clipping.
- Comparison (S3): OPD-100 retention ≥ ER-100 retention − 2/25. Retention is t035 after stage 2 minus t035 after stage 1.

S1 + S2 means scale to 5 tasks and the 10/100/1000 budgets. S1 failing while ER passes points to a bug in the target or masking. Cost: about 3 short training jobs plus about 150 eval episodes, roughly 1-2 GPU-days.
IMPL: Build on existing pieces.
- Teacher training: the expert-only MoT teacher recipe already exists. configs/training/expert300m_25demos_s250.yaml uses src/clvla/openpi_training.py (lines ~122-157): the freeze filter keeps the Gemma-2B leaves other than the action expert `_1` leaves and SigLIP frozen, and trains the expert plus projections. In src/clvla/cl_opd/config.py, VARIANTS['expert300m'] = ('gemma_2b','gemma_300m'): use this variant for every teacher, never 'lora'.
- Flow conventions: OpenPI third_party/openpi/src/openpi/models/pi0.py, compute_loss (line ~189: t ~ Beta(1.5,1)·0.999+0.001, x_t = t·ε + (1−t)·a, u = ε − a; t=1 is noise) and embed_suffix/sample_actions (KV-cache prefix path). Do not edit third_party; wrap these from new code.

Write new code (new files only; keep frozen modules and default behaviour byte-identical):
- (1) A new trainer, e.g. scripts/cl_vdistill_train.py with src/clvla/cl_vdistill/, for a full action-expert student. It computes the prefix KV cache once per batch with the shared frozen VLM and reuses it for the student and all teachers. Teacher experts are loaded as separate nnx state of the expert subtree only, merged onto one graphdef, so expert params get swapped instead of whole models being loaded. Loss: masked MSE over dims [:7] (optionally horizon rows [:5]), with separate new and old terms and the BC mixing weight β.
- (2) A replay-store builder: sample M ∈ {10, 100, 1000} (obs, action-chunk) transitions per finished task from train demos (demo_0..24) with a fixed seed. Save them per task with a manifest hash. Reuse the normalisation and padding from the OpenPI data pipeline in src/clvla/data.py.
- (3) Optimizer: AdamW with linear warmup and cosine decay, and a global-norm clip that is actually informative (log the pre-clip norm). Carry the optimizer state across stages, or reset it with warmup; decide explicitly and log the choice.
- (4) Baseline arms through the same trainer via flags: --old-loss {none, bc, vdistill}, --ewc-lambda, --anchor-prev-lambda. The default for each new option is off.
- (5) A merge script for task arithmetic / base interpolation over the expert subtree.
- (6) Evaluation: reuse scripts/combined_eval.py and src/clvla/cl_opd/matrix.py for the 5×5 success matrix, and add NBT/FWT/KT computation next to matrix.py.
- (7) A new config per experiment under configs/ with its own name:, new timestamped run directories under outputs/, a preregistration JSON in docs/, and unit tests for the loss masking and for the 'all options off == plain BC' equivalence.

Follow-up (option 2): reuse scripts/opd_lora_collect.py and src/clvla/cl_opd/buffer.py for rollouts and storage, but store stop-gradient solver states and route the targets through the new detached loss. Do not use src/clvla/ogpo/pi05_pathwise_kl.py.

Flags:
- Cost estimates are unmeasured.
- The VLA-MOPD, 2610.21522, SAMBAR, 2512.08333, SDFT and RL's Razor details are abstract-level only.
- Whether trained expert300m teachers exist for all 5 tasks, and their held-out SR, was not checked: the run outputs are not in this worktree.
OPEN: ["Current-task target: distil from teacher T_k alone, plain BC on the demos, or a β-mix. This decides whether 'OPD' also covers the new task, or only the old ones.", 'Stage-1 init: start from MoT teacher t035 (cheaper, consistent across arms) or BC from base (fairer FWT).', "Do frozen per-task experts count against the continual-learning memory budget? Keeping k teachers is the proposal's MoT assumption. The alternative is distilling only from the previous student θ_{k−1} (constant memory, LwF-style).", "What a 'transition' is in the 10/100/1000 budgets: one (obs, action chunk) per timestep, or a short window. Also whether teacher queries on stored observations are free (they are in option 1).", 'Steps per stage and the optimizer policy across stages (reset with warmup vs carry over). These must be fixed before seeing results, since checkpoints cannot be selected on held-out data.', 'Number of training seeds per arm (at least 2 for the headline arms) vs the number of arms, given 625 evaluation episodes per 5×5 matrix.', 'Whether to invest in option 2 (on-policy, detached targets) at all. Do it only if the pilot shows OPD offline < ER at low budgets, or a large gap between demo and student-state error.', 'Whether to drop the existing pathwise path-KL runs from the report or keep them as a documented negative result.']
## Critique
## Verdict: modify

The order (cheap parallel merge first, then a sequential run) is sound. Three things need fixing before any result is decisive: what the experts are, how precisely the merged weights are stored, and some misread papers.

## Top issues

1. **The s250 experts are snapshots taken partway through training, not finished experts.** In `configs/training/expert300m_25demos_s250.yaml`, 250 steps × batch 8 is 2,000 samples, which is probably under one epoch of 25 demos. The learning rate is still near its peak at that point (warmup 100, cosine horizon 2000). `notes/vinit/STATE.md:6` already decides to retrain the teachers to convergence and pick checkpoints by rollouts on demo_0..24. Both choices change how large the task vectors are. A merge result on the s250 vectors therefore says little about the converged experts. Treating "retrain?" as an open decision conflicts with a decision the project has already made.

2. **bf16 rounding can silently push the merge back to base.** `load_delta_teacher` casts every leaf to bf16 (`scripts/opd_lora_student.py:120`). The export keeps only leaves whose bf16 value changed (`opd_export_teacher_delta.py`). The relative precision of bf16 is about 2^-8. A small 250-step task vector divided by k may fall below half a bf16 step, so bf16(θ0 + τ/k) = bf16(θ0) for many coordinates. The merged model then behaves like base, and that could be misread as interference.

3. **RETAIN (2512.08333) is described wrongly.** It interpolates between the pretrained and the fine-tuned weights. It also reports that merging only the language-model backbone is enough, with the vision encoder and action expert left at their fine-tuned values. That is evidence against merging only the action expert, which is exactly what this track does. It does not establish "merge-then-continue" as an action-expert method.

4. **MergeVLA (2511.18810) is the wrong prior.** I could not find the "0% for full-parameter TA" figure in the arXiv text; it comes from a secondary summary (Emergent Mind). MergeVLA's action expert is trained from scratch, so its experts share no initialization and task vectors do not apply. Ours all start from the same base, so their failure does not predict ours.

5. **The diagnostic that separates the two failure causes is missing.** Evaluate θ0 + λτ_i for a single expert at λ ∈ {0.5, 1}. If expert i already fails at λ = 0.5, the 1/k average fails from dilution, not from interference between tasks. Without this check, a FAIL cannot be read.

6. **Simpler baselines are missing.**
   - Multitask joint BC on the train demos of all 5 tasks: one training, the upper bound for any merge.
   - Per-task expert oracle: the ceiling for the routing arm.
   - Sequential BC with the same per-task budget and init (task k from task k-1) as the teammate's OPD student, so the merge, BC and OPD arms can be compared.

7. **Compute is underestimated.** The cost of retraining is mostly the rollout-based checkpoint selection, not the training. That is several checkpoints × 5 tasks × about 25 episodes on train starts, so 1-2 GPU-days, not 5 GPU-hours.

8. **CARVE is missing from the related work.** It is a NeurIPS 2026 paper, "Skill-Preserving Continual Merging of VLA Experts"; I found the conference listing but no arXiv id. It reports 96.3% on continual LIBERO streams with MergeVLA experts, against 96.7% for keeping every expert. Its skill-specific residuals may need expert selection at test time, which I did not verify. It is the closest prior work and must be cited.

## Concrete fixes

- **Step 0.** Run the retraining already decided in STATE.md: step count and checkpoint chosen by rollouts on demo_0..24, with fresh, non-reserved seeds. Use the s250 experts only as a disclosed pilot, and disclose that their step budget was chosen on held-out val loss.
- **Step 1, free CPU checks.** Report the norms of each τ and the cosines between them. Also report the fraction of coordinates where the bf16 cast erases the merge, at λ = 1/k for k = 2 and 5. Merge in fp32 and serve in fp32 if `combined_serve --kind student` supports it (confirm this). Otherwise report the erased fraction.
- **Step 2.** Run the single-expert λ sweep (issue 5) on t035 and t063 before any 2-task merge. Add "single-expert λ = 0.5 keeps at least 60% of the expert's success" as a precondition in the preregistration. Then run the 2-task TA, TIES and interface-frozen merges as proposed.
- **Rename the sequential-arm references.** Call option 2's interpolation "sequential interpolation, a RETAIN-style θ0/θ_ft average". Add an arm that interpolates only the action-interface leaves, as a check of RETAIN's finding about parameter groups.
- **Add joint multitask BC as option 0**, in the same driver with one config.
- **Cut options 4 and 6, and fold option 3 into the EWC baseline.** With a 1-month budget and n = 25, they will not separate from TIES.
- **Unchecked numbers.** MagMax's "+3.3 with sequential init" and its λ = 0.5 setting could not be verified; check them in 2407.06322 before citing. PolicyWeave's 17.0% to 52.8% is unverified too.

Sources: [MergeVLA](https://arxiv.org/html/2511.18810v2), [MergeVLA summary (Emergent Mind)](https://www.emergentmind.com/topics/mergevla), [RETAIN](https://arxiv.org/abs/2512.08333v3), [CARVE (NeurIPS 2026)](https://neurips.cc/virtual/2026/163795)
## Critique
**Verdict: MODIFY.** Keep offline multi-teacher velocity distillation as the first method, but change the pilot, the controls and the fairness accounting before running anything.

**Top issues**

1. **ER-100 may already be at the ceiling.** I checked 2603.03818 (abstract and HTML snippets). It says plain experience replay often reaches zero forgetting on LIBERO with about 2% of the training data. Here 25 demos × ~200 steps is roughly 5k transitions per task, so 100 transitions is about 2%. If so, the pilot's S3 comparison (OPD-100 vs ER-100) cannot separate the methods. The NBT figures (0.696 / 0.608 / −0.007) and the claim that forgetting sits in the action head were not confirmed in what I could see.
2. **P1 is partly answered already.** The teammate's no-replay run took t035 to 0/25 with a full action-expert student and a frozen VLM. That run used the pathwise OPD loss, not BC, so it is suggestive only. Run seq-BC first anyway, but don't plan around "the frozen VLM may not forget".
3. **The comparison with ER is unfair as stated.** OPD keeps k frozen 300M experts, so "10 transitions per task" understates its memory by about 5×0.6 GB. It also queries the teachers at unlimited (ε, t) pairs. A fair design needs:
   - an LwF-style arm that distils only from θ_{k−1} (constant memory);
   - an oracle routing arm (task id → expert): zero forgetting, no training. It is the real upper bound and is already in the proposal;
   - the memory cost reported per arm.
4. **Compute is underestimated.** The new-task loss needs T_k trained before each stage, so a full arm costs teacher training plus distillation, not "~8 h". Either count it, or make BC the default new-task target and treat teacher-only L_new as the ablation.
5. **The thresholds are inside the noise.** At 25 episodes per cell, the binomial standard error near p=0.5 is about ±2.5/25, so S3's "−2/25" margin and P1's "≥8/25" are unreliable. Fixes:
   - use paired starts (the same held-out init states and sim seeds for every arm);
   - report Wilson CIs;
   - use 2 eval seeds per init (50 episodes) for headline cells;
   - pick margins of 4/25 or more.
6. **S2 tells you nothing.** An offline MSE against detached targets will almost never produce gradient spikes, so a ≤20 max/median ratio is satisfied by construction. Replace it with a diagnostic you can act on: velocity MSE to the teacher on student-visited states vs demo states (the "covariate gap"). It also decides whether option 2 is needed.
7. **There is no legitimate selection or tuning signal.** λ_ref, α (merge) and λ_EWC are tuned on "train-demo action MSE", the same data used for training. Hold out demo_20..24 of the train split as a validation set for these choices, and keep demo_25..49 untouched. Teacher checkpoints must not be chosen by held-out success: record that success, never select on it.
8. **The target construction is asymmetric.** In OPD, x_t comes from demo actions, but at a stored observation the teacher's conditional mean may differ from that demo's mode, for example near gripper toggles. Make the teacher-ODE-sample variant a required ablation, not an optional one.
9. **A missing reference and an unverified one.** FastOPD, arXiv 2610.02832, does on-policy velocity matching for flow VLAs and should be cited. For 2610.21522 I could confirm only the title ("Multi-Teacher On-Policy Distillation for Flow-Based VLA Models"). The "6-10 pts" and "no forgetting measured" details remain unverified.
10. **Checked and fine.** Norm stats are pinned to the base model's bundled stats (`src/clvla/openpi_training.py:217,325`), so all teachers and the student share one normalised action and state space. Keep that assertion in the new trainer. The flow convention in `pi0.py:199-200` (x_t = t·ε + (1−t)·a, u = ε − a) matches the recommendation.

**Concrete fixes**

- **Pilot (t035 → t063):**
  - arms: seq-BC, ER-10, ER-100, OPD-10, OPD-100, LwF-from-θ₁-10, and oracle routing (no training);
  - one fixed update count and β preregistered;
  - paired eval, 25 episodes, CIs reported.
- **Preregistered primary claim:** OPD-10 retention ≥ ER-10 retention + 4/25. OPD-100 vs ER-100 is secondary, and a tie there is the expected result.
- **Compute:** count teacher training in every arm's compute and memory. Default L_new to BC + β·distill, with β fixed in advance.
- **New 5×5 matrix:** evaluate only cells j ≤ k+1, about 19 of 25 (≈475 episodes), and add the FWT diagonal.
- **Teachers first:** confirm that expert300m teachers exist for all 5 tasks and measure their held-out success once. If any is below about 18/25, that task's results get a "teacher-limited" label.
- **Option 3 (merging):** α is selected on the demo_20..24 validation split only.
- **Option 2 (on-policy):** gate it on the covariate-gap diagnostic from issue 6, not on intuition.

Sources: [arXiv 2603.03818](https://arxiv.org/abs/2603.03818), [2603.03818 HTML](https://arxiv.org/html/2603.03818), [arXiv 2610.21522](https://arxiv.org/pdf/2610.21522), [FastOPD 2610.02832](https://arxiv.org/pdf/2610.02832), [VLA-MOPD 2611.12286](https://arxiv.org/pdf/2611.12286)
