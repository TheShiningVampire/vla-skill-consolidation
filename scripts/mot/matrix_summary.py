"""Success per (policy, task, mode) from combined_eval.py rows, with Wilson 95% intervals; writes <out>.json.
  scripts/py-policy scripts/mot/matrix_summary.py <eval.jsonl> [...]"""

import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from select_summary import wilson  # noqa: E402


def main(paths):
    for p in map(Path, paths):
        agg = defaultdict(lambda: [0, 0, 0])
        for r in map(json.loads, p.read_text().splitlines()):
            a = agg[(r["policy_id"], r["libero_90_index"], r["mode"])]
            a[0] += int(r["success"]); a[1] += 1; a[2] += int(r["termination"] == "error")
        rows = []
        for (pid, task, mode), (k, n, err) in sorted(agg.items()):
            lo, hi = wilson(k, n)
            rows.append({"policy_id": pid, "task": f"t{task:03d}", "mode": mode, "success": k, "episodes": n,
                         "errors": err, "rate": k / n, "wilson95": [lo, hi]})
            print(f"{pid:40s} t{task:03d} {mode} {k:3d}/{n:<3d} {k / n:5.2f} [{lo:.2f}, {hi:.2f}] errors {err}")
        p.with_suffix(".summary.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main(sys.argv[1:])
