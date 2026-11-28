"""Upload chosen MoT teacher checkpoints to a Hugging Face model repo (private by default), one folder per task:
  <profile>/<tXXX>/expert.npz            fp32 action expert + action_in/out_proj + time_mlp_in/out (EMA weights),
                                         keys = flattened param paths with '/' -> '__'
  <profile>/<tXXX>/{train_spec.yaml, signature.json, run_metadata.json, history.jsonl,
                    selection_summary.json, heldout_summary.json}
  index.json                             one row per teacher (task, step, selection and held-out success, run, commit)
Run on a compute node (multi-GB upload):
  scripts/py-policy scripts/mot/upload_teachers.py --repo USER/NAME --profile n25 RUN_DIR:STEP:COMMIT [...]
Load: scripts/combined_serve.py --kind student --adapter expert.npz (scripts/opd_lora_student.build_student_policy)."""

import argparse
import json
import subprocess
from pathlib import Path

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parents[2]


def summary_row(path, policy_id):
    if not path.exists():
        return None
    rows = [r for r in json.loads(path.read_text()) if r["policy_id"] == policy_id]
    return {r["mode"]: {"success": r["success"], "episodes": r["episodes"], "wilson95": r["wilson95"]} for r in rows} or None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--profile", default="n25")
    ap.add_argument("--public", action="store_true")
    ap.add_argument("runs", nargs="+", help="RUN_DIR:STEP:COMMIT (COMMIT = code the run trained with, from its sbatch log)")
    a = ap.parse_args()
    api = HfApi()
    api.create_repo(a.repo, repo_type="model", private=not a.public, exist_ok=True)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    index = []
    for spec in a.runs:
        run, step, train_commit = spec.rsplit(":", 2)
        run, step = Path(run), int(step)
        tag = run.name.split("_", 1)[1]
        task = "t" + tag.rsplit("-t", 1)[1]
        npz = run / "expert_npz" / f"expert_{step:05d}.npz"
        assert npz.exists(), npz
        meta = json.loads((run / "run_metadata.json").read_text())
        dst = f"{a.profile}/{task}"
        files = {"expert.npz": npz, "train_spec.yaml": run / "train_spec.yaml", "signature.json": run / "signature.json",
                 "run_metadata.json": run / "run_metadata.json", "history.jsonl": run / "history.jsonl",
                 "selection_summary.json": run / "selection" / "summary.json",
                 "heldout_summary.json": run / "heldout" / "summary.json"}
        for name, src in files.items():
            if src.exists():
                print("upload", src, "->", f"{dst}/{name}", flush=True)
                api.upload_file(path_or_fileobj=str(src), path_in_repo=f"{dst}/{name}", repo_id=a.repo,
                                commit_message=f"{task} {name} (step {step})")
        pid = f"{tag}-s{step}"
        index.append({"task": task, "libero_90_index": int(task[1:]), "profile": a.profile, "step": step,
                      "path": f"{dst}/expert.npz", "run": run.name,
                      "selection_states_0_9": summary_row(run / "selection" / "summary.json", pid),
                      "heldout_demo_25_49": summary_row(run / "heldout" / "summary.json", pid),
                      "train_commit": train_commit, "upload_commit": commit})
    idx_path = f"index_{a.profile}.json"
    try:
        old = json.loads(Path(api.hf_hub_download(a.repo, idx_path)).read_text())
    except Exception:  # noqa: BLE001 - first upload
        old = []
    keep = [r for r in old if r["task"] not in {x["task"] for x in index}]
    merged = sorted(keep + index, key=lambda r: r["task"])
    api.upload_file(path_or_fileobj=json.dumps(merged, indent=1).encode(), path_in_repo=idx_path, repo_id=a.repo,
                    commit_message=f"index {a.profile}")
    print(json.dumps(merged, indent=1))


if __name__ == "__main__":
    main()
