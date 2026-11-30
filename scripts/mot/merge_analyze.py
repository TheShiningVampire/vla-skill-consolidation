"""Preregistered verdicts for the seq5 weight-merging study (docs/CL_MERGE_SEQ5_PREREGISTRATION.json).
  python3 scripts/mot/merge_analyze.py <eval.jsonl ...>   (merge jobs, MTC joint evals, and the seq5 primary eval)"""
import json, sys
from math import comb

OLD, NEW = (35, 63, 42, 3), 16
rows = {}
for f in sys.argv[1:]:
    for l in open(f):
        r = json.loads(l)
        if r["mode"] == "ode":
            rows[(r["policy_id"], r["libero_90_index"], r["state"])] = bool(r["success"])


def score(p, tasks):
    v = [s for (q, t, _), s in rows.items() if q == p and t in tasks]
    return sum(v), len(v)


def mcnemar(a, b, tasks):
    keys = [(t, s) for (q, t, s) in rows if q == a and t in tasks]
    ab = sum(rows[(a, t, s)] and not rows[(b, t, s)] for t, s in keys)
    ba = sum(rows[(b, t, s)] and not rows[(a, t, s)] for t, s in keys)
    n = ab + ba
    p = min(1.0, 2 * sum(comb(n, i) for i in range(min(ab, ba) + 1)) / 2 ** n) if n else 1.0
    return ab, ba, p


def per_task(p):
    return {f"t{t:03d}": score(p, (t,))[0] for t in OLD + (NEW,)}


out = {}
for m in ("ta-avg-k5", "ties-k5"):
    tot, n = score(m, OLD + (NEW,)); pt = per_task(m)
    out[m] = {"total": tot, "n": n, "per_task": pt,
              "verdict": "PASS" if tot >= 72 and min(pt.values()) >= 8 else "FAIL" if tot <= 15 else "WEAK"}
for m in ("magmax-k5", "seq5-mtc-a0.5-k5", "seq5-mtc-a1k-k5"):
    ret, _ = score(m, OLD); base, _ = score("seq5-seqbc-k5", OLD); ab, ba, p = mcnemar(m, "seq5-seqbc-k5", OLD)
    out[m + " vs seqbc"] = {"retention": ret, "seqbc": base, "discordant": [ab, ba], "p": p, "plasticity": score(m, (NEW,))[0],
                            "verdict": "PASS" if ret >= base + 16 and p < 0.05 else "FAIL"}
for m in ("ta-avg-k5", "ties-k5", "magmax-k5", "seq5-mtc-a0.5-k5", "seq5-mtc-a1k-k5"):
    ab, ba, p = mcnemar(m, "seq5-opd0-k5", OLD + (NEW,))
    out[m + " vs opd0 (M2)"] = {"total": score(m, OLD + (NEW,))[0], "opd0": score("seq5-opd0-k5", OLD + (NEW,))[0], "discordant": [ab, ba], "p": p}
ab, ba, p = mcnemar("seq5-mtc-a0.5-k5", "ta-avg-k5", OLD)
out["M6 mtc-a0.5-k5 vs ta-avg-k5 (old tasks)"] = {"discordant": [ab, ba], "p": p}
d = {t: score(f"scale0.2-t{t}", (t,))[0] for t in (35, 63, 42, 3, 16)}
out["D1 scale0.2 own task"] = {"scores": d, "n_le_8": sum(v <= 8 for v in d.values()),
                               "verdict": "dilution alone explains the 1/5 average failing" if sum(v <= 8 for v in d.values()) >= 3 else "not dilution"}
out["floor scale0.0-base"] = per_task("scale0.0-base")
out["smoke scale1.0-t35"] = score("check-scale1-t35", (35,))
print(json.dumps(out, indent=1))
