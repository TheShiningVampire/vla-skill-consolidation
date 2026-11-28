"""Checkpoint-selection rollouts on the protocol's SELECTION init states (official LIBERO init states 0-9;
docs/EXPERIMENT_PROTOCOL.md section 2). Never touches held-out demo starts (demo_25..49 / demo_10..49) or test states.
Client side of scripts/combined_serve.py (any --kind); one JSON line per episode, finished keys skipped on restart.

  scripts/py-sim scripts/mot/select_eval.py --port P --policy-id ID --positions 4 --modes ode --reps 2 --out F.jsonl

Noise seed = 3_000_000 + 100_000 * position + 1_000 * state + rep (disjoint from combined_eval's held-out seeds and from
the reserved seeds 12000-12007, 13000-13007, 15000).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

from clvla.config import load_experiment_config  # noqa: E402
from clvla.evaluation import make_libero_env, run_episode  # noqa: E402
from clvla.policy import RemotePolicy  # noqa: E402
from clvla.tasks import load_manifest, resolve_tasks  # noqa: E402
from combined_eval import MetricEnv  # noqa: E402

SEED_BASE = 3_000_000
RESERVED = set(range(12000, 12008)) | set(range(13000, 13008)) | {15000}


def noise_seed(pos: int, state: int, rep: int) -> int:
    s = SEED_BASE + 100_000 * pos + 1_000 * state + rep
    assert s not in RESERVED
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--policy-id", required=True)
    ap.add_argument("--positions", required=True)
    ap.add_argument("--modes", default="ode")
    ap.add_argument("--reps", type=int, default=2, help="noise draws per init state")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import torch

    cfg = load_experiment_config(ROOT / "configs/experiment.yaml")
    states = list(cfg.splits.selection_init_states)
    assert states == list(range(10)), f"selection split changed: {states}"
    tasks = resolve_tasks(load_manifest(cfg.resolve(cfg.task_manifest)))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        done = {(r["policy_id"], r["position"], r["mode"], r["state"], r["rep"]) for r in map(json.loads, out.read_text().splitlines())}
    client = RemotePolicy("127.0.0.1", a.port, cfg.policy.action_dim, cfg.policy.replan_steps)
    wait = cfg.simulator.num_steps_wait
    for pos in map(int, a.positions.split(",")):
        rt = tasks[pos]
        inits = torch.load(str(rt.init_states_path))
        env = MetricEnv(make_libero_env(rt.bddl_path, cfg.simulator.camera_resolution, cfg.simulator.env_seed))
        for mode in a.modes.split(","):
            for rep in range(a.reps):
                for state in states:
                    key = (a.policy_id, pos, mode, state, rep)
                    if key in done:
                        continue
                    seed = noise_seed(pos, state, rep)
                    client._client.infer({"_episode_mode": mode, "_episode_seed": seed})
                    env.clear()
                    t0 = time.time()
                    r = run_episode(env, client, np.asarray(inits[state]), rt.spec.instruction, max_steps=cfg.simulator.max_steps,
                                    num_steps_wait=wait, replan_steps=cfg.policy.replan_steps, resize_size=cfg.policy.resize_size,
                                    dummy_action=cfg.simulator.dummy_action)
                    row = {"policy_id": a.policy_id, "position": pos, "libero_90_index": rt.spec.libero_90_index,
                           "task": rt.spec.name, "mode": mode, "state": state, "rep": rep, "init_source": "official_selection",
                           "noise_seed": seed, "success": bool(r.success), "steps": int(r.steps),
                           "termination": "error" if r.error else ("success" if r.success else "timeout"), "error": r.error,
                           "runtime_s": round(time.time() - t0, 1)}
                    with out.open("a") as f:
                        f.write(json.dumps(row) + "\n")
                    print(a.policy_id, pos, mode, state, rep, row["success"], row["steps"], row["runtime_s"], flush=True)


if __name__ == "__main__":
    main()
