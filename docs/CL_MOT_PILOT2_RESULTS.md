# Continual MoT student pilot t035 -> t063: results (2026-11-28)

Preregistration: `docs/CL_MOT_PILOT2_PREREGISTRATION.json` (with amendment 1). Numbers below are the preregistered
ones: one joint evaluation job (11314617, RTX PRO 6000, `outputs/cl_mot/joint_pilot2/`), held-out n25 starts
demo_25..49, ODE, 25 episodes per cell, the same starts and noise seeds for every row.

| Student | t035 (old) | t063 (new) |
|---|---|---|
| stage 1 (= MoT teacher t035) | 24 | 0 |
| seq-BC (no replay) | 17 | 25 |
| ER-10 | 24 | 25 |
| ER-100 | 25 | 24 |
| ER-1000 | 25 | 25 |
| OPD-10 (seeds 0 / 1 / 2) | 25 / 24 / 25 | 25 / 25 / 25 |
| OPD-100 | 25 | 25 |
| OPD-1000 | 24 | 25 |
| LwF-10 | 25 | 24 |

ER-10 seeds 1 and 2 were preempted and had not finished when this was written; they cannot change C1 (it needs +4 in
every seed and fails in seed 0).

## Against the preregistered thresholds
- P1 (seq-BC forgets >= 8): **FAIL**, forgetting 7 (24 -> 17). Borderline, but a fail as written.
- C1 (OPD-10 retention >= ER-10 + 4, in each seed): **FAIL** (25 vs 24 in seed 0).
- S1 (OPD-100 t035 >= 20 and t063 >= 21): pass (25, 25).
- S2 (OPD-100 >= ER-100 - 2): pass (25 vs 25).
- S3 (every replay arm's t063 >= seq-BC - 4 = 21): pass (24-25).

## Reading
With a frozen VLM and a fully trained MoT action expert, one 2000-step stage on a new task costs t035 only 7/25 without
replay, and 10 replayed frames (0.3% of t035's ~3.8k train frames) remove the forgetting. OPD, LwF and ER are all at
the ceiling, so this pilot cannot separate them. This matches 2603.03818 (pretrained VLAs resist forgetting; small
replay suffices). Per the preregistration the budgets need rethinking before scaling: a two-task, single-stage setting
is too easy.

## Secondary observations
- Evaluation is not deterministic across GPU types: the stage-1 student scored 22/25 on t035 on an RTX A6000 and 24/25
  on RTX PRO 6000s (amendment 1).
- In-job evaluations (mixed GPUs) agree within 1-2 episodes; seq-BC's in-job score was 15/25 (A6000).
