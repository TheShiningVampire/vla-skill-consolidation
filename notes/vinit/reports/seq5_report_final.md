## Stage-5 students (successes of 25 per task; retention of 100; plasticity = t016)

| run | t035 | t063 | t042 | t003 | t016 | retention /100 | plasticity /25 |
|---|---|---|---|---|---|---|---|
| er-r10 | 23/25 | 6/25 | 1/25 | 9/25 | 23/25 | 39 | 23 |
| er-r100 | 25/25 | 22/25 | 22/25 | 23/25 | 20/25 | 92 | 20 |
| er-r1000 | 25/25 | 25/25 | 25/25 | 24/25 | 19/25 | 99 | 19 |
| lwf-r10 | 18/25 | 13/25 | 6/25 | 11/25 | 23/25 | 48 | 23 |
| lwf0 | 16/25 | 6/25 | 25/25 | 25/25 | 19/25 | 72 | 19 |
| lwf0-s1 | 18/25 | 12/25 | 18/25 | 25/25 | 19/25 | 73 | 19 |
| lwf0-s2 | 16/25 | 12/25 | 25/25 | 22/25 | 21/25 | 75 | 21 |
| opd-r10 | 18/25 | 17/25 | 8/25 | 10/25 | 22/25 | 53 | 22 |
| opd-r100 | 22/25 | 23/25 | 24/25 | 24/25 | 23/25 | 93 | 23 |
| opd-r1000 | 24/25 | 25/25 | 25/25 | 24/25 | 21/25 | 98 | 21 |
| opd0 | 22/25 | 18/25 | 25/25 | 21/25 | 23/25 | 86 | 23 |
| opd0-s1 | 22/25 | 14/25 | 19/25 | 21/25 | 24/25 | 76 | 24 |
| opd0-s2 | 24/25 | 15/25 | 21/25 | 16/25 | 21/25 | 76 | 21 |
| seqbc | 0/25 | 0/25 | 0/25 | 0/25 | 23/25 | 0 | 23 |
| seqbc-s1 | 0/25 | 0/25 | 0/25 | 0/25 | 21/25 | 0 | 21 |
| seqbc-s2 | 0/25 | 0/25 | 0/25 | 0/25 | 23/25 | 0 | 23 |

## Oracle routing (each teacher on its own task)

t035 24/25 t063 24/25 t042 25/25 t003 25/25 t016 22/25; old-task oracle retention 98/100

## Preconditions

- P1: seqbc retention mean 0.00 (seeds [0, 0, 0]) <= oracle 98 - 16 = 82: **PASS**
- P2 (reported): seed-0 seqbc t035 over stages 2..5: [18, 0, 0, 0]

## Primary claim

- C2: opd0 retention [86, 76, 76] vs seqbc [0, 0, 0]; per-seed gain [86, 76, 76] (mean 79.33 >= 8: True; min >= 4: True); pooled McNemar opd0 wins 238, seqbc wins 0 of 300 pairs, p = 2.26e-72 (< 0.05: True); plasticity [23, 24, 21] vs [23, 21, 23] (mean 22.67 >= 18.33: True). **PASS**
- C3: opd0 retention [86, 76, 76] vs lwf0 [72, 73, 75]; per-seed gain [14, 3, 1] (mean 6.00 >= 8); pooled McNemar opd0 wins 58, lwf0 wins 40 of 300, p = 0.0427. **FAIL**. Higher-retention arm: opd0; lwf0 plasticity [19, 19, 21].

### Learned vs forgotten (R[j][j], success right after learning task j; needs the matrix rows)

| run | R[1][1] t035 | R[2][2] t063 | R[3][3] t042 | R[4][4] t003 | R[5][5] t016 |
|---|---|---|---|---|---|
| seqbc | 24 | 24 | 24 | 25 | 23 |
| seqbc-s1 | 24 | 25 | 25 | 25 | 21 |
| seqbc-s2 | 24 | 25 | 25 | 25 | 23 |
| opd0 | 24 | 25 | 24 | 25 | 23 |
| opd0-s1 | 24 | 24 | 25 | 25 | 24 |
| opd0-s2 | 24 | 23 | 25 | 24 | 21 |
| lwf0 | 24 | 25 | 25 | 23 | 19 |
| lwf0-s1 | 24 | 25 | 25 | 24 | 19 |
| lwf0-s2 | 24 | 25 | 25 | 25 | 21 |

## Secondary

- S1: er-r10 39 vs seqbc 0 (diff +39, needs >= +8); McNemar er-r10 wins 39, seqbc wins 0 of 100, p = 1.82e-12. **PASS**
- S2: opd-r10 53 vs er-r10 39 (diff +14, needs >= +8, p < 0.05); McNemar opd-r10 wins 25, er-r10 wins 11 of 100, p = 0.0144. **PASS**
- S3: opd-r100 93 vs er-r100 92 (diff +1, needs >= -4); McNemar opd-r100 wins 7, er-r100 wins 6 of 100, p = 0.5. **PASS**
- S4: every arm's plasticity >= seqbc mean 22.33 - 4: **PASS**
- S5: opd0 (seed 0) 86 vs er-r10 39: McNemar opd0 wins 55, er-r10 wins 8, p = 4.88e-10; oracle 98
- S5: lwf0 (seed 0) 72 vs er-r10 39: McNemar lwf0 wins 46, er-r10 wins 13, p = 9.58e-06; oracle 98
- S6: lwf-r10 48 vs er-r10 39: McNemar lwf-r10 wins 22, er-r10 wins 13, p = 0.0877
- S6: lwf-r10 48 vs opd-r10 53: McNemar lwf-r10 wins 19, opd-r10 wins 24, p = 0.82

## Seed-0 arms: final SR, NBT, FWT (matrix rows)

| arm | final SR (5 tasks) [95% CI] | NBT | FWT |
|---|---|---|---|
| seqbc | 0.184 [0.126, 0.261] | 0.912 | 0.960 |
| er-r10 | 0.496 [0.410, 0.582] | 0.519 | 0.980 |
| er-r100 | 0.896 [0.830, 0.938] | 0.028 | 0.920 |
| er-r1000 | 0.944 [0.889, 0.973] | -0.020 | 0.910 |
| opd-r10 | 0.600 [0.512, 0.682] | 0.472 | 0.960 |
| opd-r100 | 0.928 [0.869, 0.962] | 0.029 | 0.970 |
| opd-r1000 | 0.952 [0.899, 0.978] | 0.001 | 0.950 |
| lwf-r10 | 0.568 [0.480, 0.652] | 0.412 | 0.950 |
| opd0 | 0.872 [0.802, 0.920] | 0.211 | 0.970 |
| lwf0 | 0.728 [0.644, 0.798] | 0.193 | 0.920 |

## Verdicts

{
 "P1": true,
 "C2": true,
 "C3": false,
 "headline": "opd0",
 "S1": true,
 "S2": true,
 "S3": true,
 "S4": true
}
