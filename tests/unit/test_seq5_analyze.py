import importlib.util
import json
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "seq5_analyze", Path(__file__).resolve().parents[2] / "scripts" / "mot" / "seq5_analyze.py")
sa = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sa)


def test_mcnemar_exact():
    assert sa.mcnemar_one_sided(0, 0) == 1.0
    assert abs(sa.mcnemar_one_sided(5, 0) - 1 / 32) < 1e-12
    assert abs(sa.mcnemar_one_sided(3, 1) - 5 / 16) < 1e-12
    assert sa.mcnemar_one_sided(0, 5) == 1.0


def test_wilson_bounds():
    lo, hi = sa.wilson(25, 25)
    assert hi > 0.9999 and 0.86 < lo < 0.87
    lo, hi = sa.wilson(0, 25)
    assert lo < 1e-4 and 0.13 < hi < 0.14


def _rows(pid, task_succ):
    out = []
    for task, ks in task_succ.items():
        for s in range(25):
            out.append({"policy_id": pid, "libero_90_index": task, "state": 25 + s, "mode": "ode",
                        "success": s < ks, "error": ""})
    return out


def test_load_pairs_and_conflicts(tmp_path):
    a = tmp_path / "a.jsonl"
    b = tmp_path / "b.jsonl"
    rows = _rows("seq5-x-k5", {35: 20, 63: 10, 42: 5, 3: 0, 16: 25})
    a.write_text("\n".join(json.dumps(r) for r in rows))
    flipped = dict(rows[0], success=not rows[0]["success"])
    b.write_text(json.dumps(flipped))
    data, conflicts = sa.load([str(a), str(b)])
    assert sa.retention(data["seq5-x-k5"]) == (35, 100)
    assert sa.succ(data["seq5-x-k5"], 16) == (25, 25)
    assert len(conflicts) == 1


def test_discordant_counts():
    a = {(35, i): i < 20 for i in range(25)}
    b = {(35, i): i < 10 for i in range(25)}
    assert sa.discordant(a, b) == (10, 0, 25)
