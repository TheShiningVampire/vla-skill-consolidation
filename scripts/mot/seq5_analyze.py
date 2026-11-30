"""Score the 5-task continual MoT study against docs/CL_MOT_SEQ5_PREREGISTRATION.json.

Reads combined_eval rows (jsonl) from any number of files, keyed by policy_id. Stage-k students are named
`seq5-<arm>-k<k>` (k = 2..5), the stage-1 student `seq5-stage1`, teachers `teacher-t<NNN>`. Paired starts are
(task, start index); McNemar is the exact one-sided binomial test on discordant pairs, pooled where stated.
  scripts/py-policy scripts/mot/seq5_analyze.py <eval.jsonl> [<eval.jsonl> ...] [--out report.md]
Rows of the same (policy_id, task, state, mode) seen in several files must agree (determinism check); the first is kept.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict

SEQ = [35, 63, 42, 3, 16]
OLD = SEQ[:4]
NEW = SEQ[4]
TNAME = {35: "t035", 63: "t063", 42: "t042", 3: "t003", 16: "t016"}
SEEDS = {"seqbc": ["seqbc", "seqbc-s1", "seqbc-s2"], "opd0": ["opd0", "opd0-s1", "opd0-s2"],
         "lwf0": ["lwf0", "lwf0-s1", "lwf0-s2"]}
SEED0_ARMS = ["seqbc", "er-r10", "er-r100", "er-r1000", "opd-r10", "opd-r100", "opd-r1000", "lwf-r10", "opd0", "lwf0"]


def mcnemar_one_sided(b: int, c: int) -> float:
    """P(X >= b) for X ~ Binomial(b + c, 1/2): evidence that A (wins b) beats B (wins c). 1.0 when no discordant pairs."""
    n = b + c
    if n == 0:
        return 1.0
    return sum(math.comb(n, i) for i in range(b, n + 1)) / 2 ** n


def wilson(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def load(paths: list[str], mode: str = "ode") -> tuple[dict, list[str]]:
    """policy_id -> {(libero_index, state): success}. Returns also a list of determinism conflicts."""
    out: dict = defaultdict(dict)
    conflicts = []
    for p in paths:
        with open(p) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                if r.get("mode", "ode") != mode:
                    continue
                key = (int(r["libero_90_index"]), int(r["state"]))
                s = bool(r["success"]) and not r.get("error")
                pid = r["policy_id"]
                if key in out[pid] and out[pid][key] != s:
                    conflicts.append(f"{pid} {TNAME.get(key[0], key[0])} start {key[1]}: {out[pid][key]} vs {s} ({p})")
                    continue
                out[pid].setdefault(key, s)
    return out, conflicts


def succ(rows: dict, task: int) -> tuple[int, int]:
    v = [s for (t, _), s in rows.items() if t == task]
    return sum(v), len(v)


def retention(rows: dict) -> tuple[int, int]:
    k = n = 0
    for t in OLD:
        a, b = succ(rows, t)
        k += a
        n += b
    return k, n


def discordant(a: dict, b: dict, tasks=OLD) -> tuple[int, int, int]:
    """(a wins, b wins, paired starts) over shared (task, start) keys."""
    wa = wb = n = 0
    for key, sa in a.items():
        if key[0] not in tasks or key not in b:
            continue
        n += 1
        sb = b[key]
        wa += sa and not sb
        wb += sb and not sa
    return wa, wb, n


class Report:
    def __init__(self, data: dict):
        self.d = data
        self.lines: list[str] = []

    def p(self, s: str = "") -> None:
        self.lines.append(s)

    def rows(self, run: str, k: int = 5) -> dict | None:
        return self.d.get(f"seq5-{run}-k{k}")

    def ret(self, run: str) -> int | None:
        r = self.rows(run)
        if r is None:
            return None
        k, n = retention(r)
        return k if n == 100 else None

    def plast(self, run: str) -> int | None:
        r = self.rows(run)
        if r is None:
            return None
        k, n = succ(r, NEW)
        return k if n == 25 else None

    def compare(self, a_runs: list[str], b_runs: list[str]) -> tuple[int, int, int, float]:
        wa = wb = n = 0
        for a, b in zip(a_runs, b_runs):
            ra, rb = self.rows(a), self.rows(b)
            if ra is None or rb is None:
                continue
            x, y, m = discordant(ra, rb)
            wa, wb, n = wa + x, wb + y, n + m
        return wa, wb, n, mcnemar_one_sided(wa, wb)


def build(data: dict) -> tuple[str, dict]:
    R = Report(data)
    verdict: dict = {}
    P = R.p

    def fmt(x):
        return "n/a" if x is None else str(x)

    P("## Stage-5 students (successes of 25 per task; retention of 100; plasticity = t016)")
    P()
    P("| run | " + " | ".join(TNAME[t] for t in SEQ) + " | retention /100 | plasticity /25 |")
    P("|---|" + "---|" * (len(SEQ) + 2))
    runs = sorted({pid[5:-3] for pid in data if pid.startswith("seq5-") and pid.endswith("-k5")})
    for run in runs:
        r = R.rows(run)
        cells = []
        for t in SEQ:
            k, n = succ(r, t)
            cells.append(f"{k}/{n}" if n else "-")
        P(f"| {run} | " + " | ".join(cells) + f" | {fmt(R.ret(run))} | {fmt(R.plast(run))} |")
    P()

    # Oracle routing: each teacher on its own task (t035 teacher = stage-1 student).
    orc = {}
    for t in SEQ:
        pid = "seq5-stage1" if t == 35 else f"teacher-{TNAME[t]}"
        if pid in data:
            k, n = succ(data[pid], t)
            if n:
                orc[t] = (k, n)
    oracle_ret = sum(orc[t][0] for t in OLD) if all(t in orc for t in OLD) else None
    P("## Oracle routing (each teacher on its own task)")
    P()
    P(" ".join(f"{TNAME[t]} {orc[t][0]}/{orc[t][1]}" for t in SEQ if t in orc) + f"; old-task oracle retention {fmt(oracle_ret)}/100")
    P()

    def mean(xs):
        xs = [x for x in xs if x is not None]
        return sum(xs) / len(xs) if xs else None

    seq_ret = [R.ret(r) for r in SEEDS["seqbc"]]
    m_seq = mean(seq_ret)
    P("## Preconditions")
    P()
    if oracle_ret is not None and m_seq is not None:
        ok = m_seq <= oracle_ret - 16
        verdict["P1"] = ok
        P(f"- P1: seqbc retention mean {m_seq:.2f} (seeds {seq_ret}) <= oracle {oracle_ret} - 16 = {oracle_ret - 16}: "
          f"**{'PASS' if ok else 'FAIL'}**")
    else:
        P("- P1: not computable (missing rows)")
    traj = []
    for k in range(2, 6):
        r = data.get(f"seq5-seqbc-k{k}")
        traj.append(succ(r, 35)[0] if r else None)
    P(f"- P2 (reported): seed-0 seqbc t035 over stages 2..5: {traj}")
    P()

    P("## Primary claim")
    P()
    o_ret = [R.ret(r) for r in SEEDS["opd0"]]
    l_ret = [R.ret(r) for r in SEEDS["lwf0"]]
    o_pl = [R.plast(r) for r in SEEDS["opd0"]]
    s_pl = [R.plast(r) for r in SEEDS["seqbc"]]
    l_pl = [R.plast(r) for r in SEEDS["lwf0"]]
    if None not in o_ret + seq_ret + o_pl + s_pl:
        diffs = [a - b for a, b in zip(o_ret, seq_ret)]
        wa, wb, n, p = R.compare(SEEDS["opd0"], SEEDS["seqbc"])
        c_mean = mean(diffs) >= 8
        c_each = min(diffs) >= 4
        c_p = p < 0.05
        c_pl = mean(o_pl) >= mean(s_pl) - 4
        ok = c_mean and c_each and c_p and c_pl
        verdict["C2"] = ok
        P(f"- C2: opd0 retention {o_ret} vs seqbc {seq_ret}; per-seed gain {diffs} (mean {mean(diffs):.2f} >= 8: "
          f"{c_mean}; min >= 4: {c_each}); pooled McNemar opd0 wins {wa}, seqbc wins {wb} of {n} pairs, p = {p:.3g} "
          f"(< 0.05: {c_p}); plasticity {o_pl} vs {s_pl} (mean {mean(o_pl):.2f} >= {mean(s_pl) - 4:.2f}: {c_pl}). "
          f"**{'PASS' if ok else 'FAIL'}**")
    else:
        P("- C2: not computable (missing rows)")
    if None not in o_ret + l_ret:
        diffs = [a - b for a, b in zip(o_ret, l_ret)]
        wa, wb, n, p = R.compare(SEEDS["opd0"], SEEDS["lwf0"])
        ok = mean(diffs) >= 8 and p < 0.05
        verdict["C3"] = ok
        head = "opd0" if mean(o_ret) > mean(l_ret) else "lwf0"
        verdict["headline"] = head if verdict.get("C2") else None
        P(f"- C3: opd0 retention {o_ret} vs lwf0 {l_ret}; per-seed gain {diffs} (mean {mean(diffs):.2f} >= 8); pooled "
          f"McNemar opd0 wins {wa}, lwf0 wins {wb} of {n}, p = {p:.3g}. **{'PASS' if ok else 'FAIL'}**. "
          f"Higher-retention arm: {head}; lwf0 plasticity {l_pl}.")
    P()
    P("### Learned vs forgotten (R[j][j], success right after learning task j; needs the matrix rows)")
    P()
    P("| run | " + " | ".join(f"R[{j + 1}][{j + 1}] {TNAME[t]}" for j, t in enumerate(SEQ)) + " |")
    P("|---|" + "---|" * len(SEQ))
    for run in SEEDS["seqbc"] + SEEDS["opd0"] + SEEDS["lwf0"]:
        cells = []
        for j, t in enumerate(SEQ):
            pid = "seq5-stage1" if j == 0 else f"seq5-{run}-k{j + 1}"
            r = data.get(pid)
            cells.append(str(succ(r, t)[0]) if r and succ(r, t)[1] else "-")
        P(f"| {run} | " + " | ".join(cells) + " |")
    P()

    P("## Secondary")
    P()

    def line(name, a, b, thr, need_p=False):
        ra, rb = R.ret(a), R.ret(b)
        if ra is None or rb is None:
            P(f"- {name}: not computable")
            return
        wa, wb, n, p = R.compare([a], [b])
        ok = ra - rb >= thr and (p < 0.05 if need_p else True)
        verdict[name] = ok
        P(f"- {name}: {a} {ra} vs {b} {rb} (diff {ra - rb:+d}, needs >= {thr:+d}{', p < 0.05' if need_p else ''}); "
          f"McNemar {a} wins {wa}, {b} wins {wb} of {n}, p = {p:.3g}. **{'PASS' if ok else 'FAIL'}**")

    line("S1", "er-r10", "seqbc", 8)
    line("S2", "opd-r10", "er-r10", 8, need_p=True)
    line("S3", "opd-r100", "er-r100", -4)
    sp = mean(s_pl)
    if sp is not None:
        bad = [(r, R.plast(r)) for r in runs if R.plast(r) is not None and R.plast(r) < sp - 4]
        verdict["S4"] = not bad
        P(f"- S4: every arm's plasticity >= seqbc mean {sp:.2f} - 4: **{'PASS' if not bad else 'FAIL'}**"
          + (f"; below: {bad}" if bad else ""))
    for a in ["opd0", "lwf0"]:
        ra, rb = R.ret(a), R.ret("er-r10")
        if ra is not None and rb is not None:
            wa, wb, n, p = R.compare([a], ["er-r10"])
            P(f"- S5: {a} (seed 0) {ra} vs er-r10 {rb}: McNemar {a} wins {wa}, er-r10 wins {wb}, p = {p:.3g}; "
              f"oracle {fmt(oracle_ret)}")
    for b in ["er-r10", "opd-r10"]:
        ra, rb = R.ret("lwf-r10"), R.ret(b)
        if ra is not None and rb is not None:
            wa, wb, n, p = R.compare(["lwf-r10"], [b])
            P(f"- S6: lwf-r10 {ra} vs {b} {rb}: McNemar lwf-r10 wins {wa}, {b} wins {wb}, p = {p:.3g}")
    P()

    P("## Seed-0 arms: final SR, NBT, FWT (matrix rows)")
    P()
    P("| arm | final SR (5 tasks) [95% CI] | NBT | FWT |")
    P("|---|---|---|---|")
    for arm in SEED0_ARMS:
        Rm = {}
        for k in range(1, 6):
            pid = "seq5-stage1" if k == 1 else f"seq5-{arm}-k{k}"
            r = data.get(pid)
            if r is None:
                continue
            for j, t in enumerate(SEQ):
                a, n = succ(r, t)
                if n:
                    Rm[(k, j + 1)] = a / n
        r5 = R.rows(arm)
        if r5 is None:
            continue
        tot = sum(succ(r5, t)[0] for t in SEQ)
        ntot = sum(succ(r5, t)[1] for t in SEQ)
        lo, hi = wilson(tot, ntot)
        nbt_terms = []
        for j in range(1, 5):
            ks = [k for k in range(j + 1, 6) if (k, j) in Rm and (j, j) in Rm]
            if ks:
                nbt_terms.append(sum(Rm[(j, j)] - Rm[(k, j)] for k in ks) / len(ks))
        nbt = sum(nbt_terms) / len(nbt_terms) if len(nbt_terms) == 4 else None
        fw = [Rm[(j, j)] for j in range(2, 6) if (j, j) in Rm]
        fwt = sum(fw) / len(fw) if len(fw) == 4 else None
        P(f"| {arm} | {tot / ntot:.3f} [{lo:.3f}, {hi:.3f}] | {'n/a' if nbt is None else f'{nbt:.3f}'} | "
          f"{'n/a' if fwt is None else f'{fwt:.3f}'} |")
    P()
    return "\n".join(R.lines), verdict


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--out")
    ap.add_argument("--mode", default="ode")
    a = ap.parse_args(argv)
    data, conflicts = load(a.files, a.mode)
    text, verdict = build(data)
    if conflicts:
        text += "\n## Determinism conflicts (same policy, task and start, different outcome)\n\n" + "\n".join(
            f"- {c}" for c in conflicts) + "\n"
    text += "\n## Verdicts\n\n" + json.dumps(verdict, indent=1) + "\n"
    if a.out:
        with open(a.out, "w") as f:
            f.write(text)
    sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
