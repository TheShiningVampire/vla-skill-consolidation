# Audit of the per-task teacher training pipeline (2026-11-28)

Read-only audit of `scripts/train_specialists.py`, `src/clvla/openpi_training.py` and the openpi code. Line references are to commit a8db5f7.

## Correct
- **The expert-mode freeze filter is right.** It freezes `PaliGemma/img` and every `llm` leaf without `_1` (`src/clvla/openpi_training.py:136-138`).
  - Trainable: the action expert's `_1` layers, including the adaRMS modulation, plus `action_in/out_proj` and `time_mlp_*`. That is about 430M params.
  - Runtime probes and a post-training gate check it (`openpi_training.py:42-43,278-279`, `training_core.py:271-276`).
- **LoRA mode also adapts Gemma 2B** (rank 16) and the expert (rank 32). So LoRA teachers are not action-expert-only.
- Norm stats are the base checkpoint's and are checked at every save.
- Image rotation and resize match eval.
- Trainable params stay fp32.

## Problems
1. **Undertrained.** 250 steps × batch 8 is about 0.54 epochs on t035 and 0.37 on t063. The LR is still near its peak at step 250 (warmup 100, cosine over 2000).
2. **Held-out leak.** The validation set is demo_25..49 (`configs/datasets/processed_v1.yaml:26-28`), so the s250 budget was chosen on held-out data. It is also computed on only the first ~400 frames, about 3 demos.
3. **No EMA**, while upstream `pi05_libero` uses 0.999. Weight decay is 1e-10.
4. **Only the latest checkpoint is kept** (`max_to_keep=1`, `keep_period=None`), so checkpoints cannot be selected.
5. **Resume caveats:**
   - the resume signature includes the git commit;
   - nothing can resume before the first save;
   - data order restarts after a resume;
   - the parallel launcher restarts runs instead of resuming them.
6. **W&B logs to the teammate's entity.**

## Checkpoint selection allowed by the protocol
- Official LIBERO init states 0-9: `run_eval.py --init-source official --split selection` (`docs/EXPERIMENT_PROTOCOL.md:33`).
- Development random starts 960000+.
- Never demo_25..49.

## Recommended recipe (to confirm with a memory probe)
- Batch 32, 3000-4000 steps, warmup 200, cosine to 5e-6 over the full run, peak 5e-5.
- EMA 0.999, keep every 250 steps.
- Expected memory: about 25-35 GiB at batch 32, which needs a 48 GB card.
