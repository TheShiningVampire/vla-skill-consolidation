"""Success per checkpoint from select_eval.py rows (Wilson 95% interval). Writes <dir>/summary.json next to the input.
  scripts/py-policy scripts/mot/select_summary.py <selection/select.jsonl> [...]"""

import json
import math
import sys
from collections import defaultdict
from pathlib import Path


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def main(paths):
    for p in map(Path, paths):
        agg = defaultdict(lambda: [0, 0, 0])
        for r in map(json.loads, p.read_text().splitlines()):
            a = agg[(r["policy_id"], r["mode"])]
            a[0] += int(r["success"]); a[1] += 1; a[2] += int(r["termination"] == "error")
        rows = []
        for (pid, mode), (k, n, err) in sorted(agg.items(), key=lambda kv: (kv[0][1], int(kv[0][0].rsplit("-s", 1)[1]))):
            lo, hi = wilson(k, n)
            rows.append({"policy_id": pid, "mode": mode, "success": k, "episodes": n, "errors": err, "rate": k / n, "wilson95": [lo, hi]})
            print(f"{pid:45s} {mode} {k:3d}/{n:<3d} {k / n:5.2f} [{lo:.2f}, {hi:.2f}] errors {err}")
        (p.parent / "summary.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main(sys.argv[1:])
