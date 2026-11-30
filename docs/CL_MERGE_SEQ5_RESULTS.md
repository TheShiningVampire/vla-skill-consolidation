# Weight merging of MoT experts, 5-task sequence: results (2026-11-30 07:30 EST)

Preregistration: docs/CL_MERGE_SEQ5_PREREGISTRATION.json (+ amendment 1, both before any result). Design note and
critique: notes/vinit/design-cl-merge-seq5.md. Code 111bc7d. Verdicts: scripts/mot/merge_analyze.py ->
notes/vinit/reports/merge_seq5_verdicts.json. All evaluations: held-out demo_25..49, ODE, 25 per task, RTX PRO 6000
(same starts, noise seeds and GPU type as the seq5 joint eval). Order t035 -> t063 -> t042 -> t003 -> t016.

## Final models (k = 5), successes out of 25

| Model | t035 | t063 | t042 | t003 | t016 | Total /125 | Old /100 |
|---|---|---|---|---|---|---|---|
| Oracle (each teacher on its task) | 24 | 24 | 25 | 25 | 22 | 120 | 98 |
| TA average (lam 1/5) | 0 | 10 | 0 | 0 | 0 | 10 | 10 |
| TIES (top 20%, lam 1) | 0 | 1 | 0 | 0 | 0 | 1 | 1 |
| MagMax over seqbc checkpoints | 1 | 1 | 0 | 0 | 10 | 12 | 2 |
| TA sum, lam 0.4 / 0.6 / 0.8 / 1.0 | | | | | | 2 / 0 / 0 / 2 | |
| Merge-then-continue, alpha 0.5 | 5 | 6 | 0 | 0 | 1 | 12 | 11 |
| Merge-then-continue, alpha 1/k | 17 | 10 | 0 | 0 | 0 | 27 | 27 |
| Base pi05_libero (floor) | 1 | 0 | 0 | 0 | 0 | 1 | 1 |
| seqbc (seq5, seed 0) | 0 | 0 | 0 | 0 | 23 | 23 | 0 |
| opd0 (seq5, seed 0) | 22 | 18 | 25 | 21 | 23 | 109 | 86 |

## Verdicts
- M1a ta-avg-k5: FAIL (10 <= 15). M1b ties-k5: FAIL (1). Reported separately as preregistered.
- L1 lam selection (official init states 0-9, 50 episodes per lam): lam 0.2 / 0.4 / 0.6 / 0.8 / 1.0 = 5 / 0 / 1 / 0 / 0
  -> lam* = 0.2 = the average; tuned result = 10/125.
- D1 dilution: theta_0 + 0.2 tau_i on its own task = t035 0, t063 4, t042 0, t003 0, t016 0 (5 of 5 <= 8). A 1/5
  average fails from dilution alone, before any interference between tasks.
- M3 magmax-k5 vs seqbc: FAIL (retention 2 vs 0, p = 0.5).
- M4 mtc-a0.5-k5 vs seqbc: FAIL (11 vs 0, p = 0.001, below +16); plasticity 1/25 (secondary FAIL).
- M5 mtc-a1k-k5 vs seqbc: PASS (27 vs 0, 27/0 discordant, p = 1.5e-8); plasticity 0/25.
- M2 (descriptive) vs opd0-k5 (109/125): every merge is far below (TA 10, TIES 1, MagMax 12, MTC 12 / 27; all p < 1e-19).
- M6 mtc-a0.5-k5 vs ta-avg-k5 on old tasks: 10/9 discordant, p = 1.0.
- Smoke: theta_0 + 1.0 tau_t035 on t035 = 23/25 (teacher 24): the merge and serving path is sound.

## Success matrices (rows = after task k, all 5 tasks)

| Model | k | t035 | t063 | t042 | t003 | t016 |
|---|---|---|---|---|---|---|
| TA avg | 2 | 5 | 22 | 0 | 0 | 0 |
| | 3 | 0 | 17 | 0 | 0 | 0 |
| | 4 | 0 | 6 | 0 | 0 | 0 |
| TIES | 2 | 10 | 23 | 0 | 0 | 0 |
| | 3 | 0 | 9 | 0 | 0 | 0 |
| | 4 | 2 | 14 | 0 | 0 | 0 |
| MagMax | 2 | 22 | 19 | 0 | 0 | 0 |
| | 3 | 0 | 3 | 9 | 0 | 0 |
| | 4 | 11 | 3 | 12 | 0 | 0 |
| MTC a=0.5 | 2 | 24 | 14 | 0 | 0 | 0 |
| | 3 | 3 | 8 | 2 | 0 | 0 |
| | 4 | 15 | 11 | 0 | 0 | 0 |
| MTC a=1/k | 2 | 24 | 16 | 0 | 0 | 0 |
| | 3 | 7 | 12 | 0 | 0 | 0 |
| | 4 | 17 | 15 | 0 | 0 | 0 |

MTC before the interpolation (trained EMA, own task): a=0.5 t063 25, t042 25, t003 24, t016 22; a=1/k t063 25,
t042 24, t003 25, t016 25. Every stage learns its task; the interpolation removes it (stage k=2 is the same config in
both arms: 14 vs 16 on t063 is training/eval nondeterminism).

## Reading
- Weight merging of these full action-expert fine-tunes does not integrate skills beyond two tasks. Task vectors are
  nearly orthogonal (pairwise cosine 0.08-0.16), and for 87% of coordinates at least two of the five disagree in sign;
  the 5-way average has norm 11.0 against ~20 per expert. Scaling a single expert to 1/5 already destroys it (D1), and
  scaling the sum up (lam 0.4-1.0) destroys everything else, so no single lam works.
- Merge-then-continue keeps some of the first two tasks (the ones that dominate the running average) and never keeps
  t042/t003/t016 after the next merge. alpha = 1/k retains more (27/100) but keeps 0/25 of the newest task.
- Offline expert-guided distillation (opd0, 109/125 with no stored frames) is far better than every merge here.

## Limitations
- One training seed for MTC; merges are deterministic. 25 episodes per cell.
- Only the action expert is merged (MoT: the VLM is frozen and shared), so per-task differences all live in the merged
  parameters.
- Not tried: merging with frozen action interface (option 5 of research_merge_opd.md), Fisher/RegMean, per-task
  routing (the third integration method), merge followed by OPD repair.
