"""Build one merged MoT expert npz from a merge config (configs/cl_merge/*.yaml) and a spec name; write a manifest.

  scripts/py-policy scripts/mot/merge_experts.py --config configs/cl_merge/seq5-merge.yaml --base-cache B.npz --extract-base
  scripts/py-policy scripts/mot/merge_experts.py --config C --base-cache B.npz --spec ta-avg-k5 --out M.npz --manifest M.json

Spec names (tasks in config `sequence` order; k = number of tasks merged, the first k):
  ta-avg-k{k}         Task Arithmetic, lam = 1/k, over the first k per-task teachers (parallel continual merging)
  ta-l{lam}-k{k}      Task Arithmetic with a fixed lam
  ties-k{k}           TIES, keep 0.2, lam 1, over the first k teachers
  magmax-k{k}         MagMax, lam 1, over the sequential seqbc checkpoints 1..k (stage 1 = the first teacher)
  scale{lam}-t{task}  base + lam * tau of one teacher (dilution diagnostic)
The base (theta_0) is the pi05_libero checkpoint's expert leaves as stored (the trainer's initial fp32 masters),
extracted once into --base-cache. Merging runs on CPU in fp32.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from clvla.mot_merge import diagnostics, merge_magmax, merge_ta, merge_ties  # noqa: E402
from clvla.mot_student import is_expert_leaf, load_expert_npz  # noqa: E402


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def extract_base(cache: Path) -> None:
    from flax import traverse_util
    import openpi.models.model as _model

    from clvla.config import load_experiment_config

    ecfg = load_experiment_config(ROOT / "configs/experiment.yaml")
    loaded = _model.restore_params(str(Path(ecfg.checkpoint.local_dir) / "params"), restore_type=np.ndarray)
    flat = traverse_util.flatten_dict(loaded, sep="/")
    keep = {k: np.asarray(v) for k, v in flat.items() if is_expert_leaf(k)}
    dtypes = sorted({str(v.dtype) for v in keep.values()})
    out = {k.replace("/", "__"): np.asarray(v, np.float32) for k, v in keep.items()}
    tmp = cache.with_name("." + cache.name + ".partial.npz")
    np.savez(tmp, **out)
    tmp.replace(cache)
    cache.with_suffix(".json").write_text(json.dumps({"leaves": len(out), "stored_dtypes": dtypes,
                                                      "sha256": sha_file(cache)}, indent=1))
    print(f"[merge] base: {len(out)} leaves, stored {dtypes} -> {cache}")


def resolve(cfg: dict, spec: str):
    """spec -> (method, kwargs, list of expert npz paths, label per expert)."""
    seq = [int(x) for x in cfg["sequence"]]
    teach = {int(k): v for k, v in cfg["teachers"].items()}
    m = re.fullmatch(r"ta-(avg|l[0-9.]+)-k([1-9])", spec)
    if m:
        k = int(m.group(2)); lam = 1.0 / k if m.group(1) == "avg" else float(m.group(1)[1:])
        return "ta", {"lam": lam}, [teach[t] for t in seq[:k]], [f"t{t:03d}" for t in seq[:k]]
    m = re.fullmatch(r"ties-k([1-9])", spec)
    if m:
        k = int(m.group(1))
        return "ties", {"keep": 0.2, "lam": 1.0}, [teach[t] for t in seq[:k]], [f"t{t:03d}" for t in seq[:k]]
    m = re.fullmatch(r"magmax-k([1-9])", spec)
    if m:
        k = int(m.group(1)); run = Path(cfg["seqbc_run"])
        paths = [teach[seq[0]]] + [str(run / f"stage{j}" / "final.npz") for j in range(2, k + 1)]
        return "magmax", {"lam": 1.0}, paths, [f"seqbc-k{j}" for j in range(1, k + 1)]
    m = re.fullmatch(r"scale([0-9.]+)-t([0-9]+)", spec)
    if m:
        t = int(m.group(2))
        return "ta", {"lam": float(m.group(1))}, [teach[t]], [f"t{t:03d}"]
    raise SystemExit(f"unknown spec {spec!r}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--base-cache", required=True)
    ap.add_argument("--extract-base", action="store_true")
    ap.add_argument("--spec")
    ap.add_argument("--out")
    ap.add_argument("--manifest")
    ap.add_argument("--no-diag", action="store_true")
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text())
    cache = Path(a.base_cache)
    if a.extract_base:
        extract_base(cache)
        return 0
    t0 = time.time()
    method, kw, paths, labels = resolve(cfg, a.spec)
    base = load_expert_npz(cache)
    experts = [load_expert_npz(p) for p in paths]
    fn = {"ta": merge_ta, "ties": merge_ties, "magmax": merge_magmax}[method]
    merged = fn(base, experts, **kw)
    out = Path(a.out)
    tmp = out.with_name("." + out.name + ".partial.npz")
    np.savez(tmp, **{k.replace("/", "__"): v.astype(np.float32) for k, v in merged.items()})
    tmp.replace(out)
    man = {"spec": a.spec, "method": method, "kwargs": kw, "experts": dict(zip(labels, paths)),
           "expert_sha256": {lab: sha_file(p) for lab, p in zip(labels, paths)},
           "base_cache": str(cache), "base_sha256": json.loads(cache.with_suffix(".json").read_text())["sha256"],
           "merged_sha256": sha_file(out), "config": a.config}
    if not a.no_diag:
        man["diagnostics"] = diagnostics(base, experts, merged)
    man["seconds"] = round(time.time() - t0, 1)
    Path(a.manifest).write_text(json.dumps(man, indent=1))
    print(json.dumps({k: man[k] for k in ("spec", "method", "kwargs", "merged_sha256")}))
    if "diagnostics" in man:
        print(json.dumps(man["diagnostics"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
