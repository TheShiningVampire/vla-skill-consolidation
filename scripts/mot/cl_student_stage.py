"""One stage of a continual MoT-student run (src/clvla/mot_student.py has the loss and the arms).
Stage k (k >= 2) trains on task sequence[k-1], starting from stage k-1's final student (stage 1 = `init_npz`).
Replay: `replay_per_task` frames per earlier task, drawn once from that task's train demos with a fixed seed and kept
in host memory; batches are 1:1 current:replay for every arm except seqbc. Optimizer and LR schedule restart each stage.
Writes <run>/stage<k>/{history.jsonl, replay_manifest.json, expert_npz/expert_<step>.npz (EMA, fp32), done.json}.
  CLVLA_USE_GPU=1 scripts/py-policy scripts/mot/cl_student_stage.py --config configs/cl_mot/<cfg>.yaml --run <dir> --stage k
"""

from __future__ import annotations

import argparse
import dataclasses
import functools
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from clvla.config import load_experiment_config  # noqa: E402
from clvla.lerobot_convert import repo_ids  # noqa: E402
from clvla.mot_merge import interpolate, merge_alpha  # noqa: E402
from clvla.mot_student import (batch_plan, load_expert_npz, make_loss_fn, needs_teachers,  # noqa: E402
                               per_sample_weights, sample_replay_indices, uses_replay, uses_swap)
from clvla.openpi_training import ASSET_ID, build_train_config, load_openpi_train_module, norm_stats_equal  # noqa: E402
from clvla.training_core import GateFailure, TrainSpec  # noqa: E402


def load_cfg(path):
    c = yaml.safe_load(Path(path).read_text())
    for k in ("name", "arm", "lam", "replay_per_task", "sequence", "profile", "init_npz", "base_spec", "train"):
        if k not in c:
            raise SystemExit(f"config missing {k}")
    if needs_teachers(c["arm"]) and not set(c["sequence"]) <= set(c.get("teachers", {})):
        raise SystemExit(f"{c['arm']} needs a teacher npz for every task in the sequence")
    if uses_replay(c["arm"]) and int(c["replay_per_task"]) < 1:
        raise SystemExit(f"arm {c['arm']} needs replay_per_task >= 1")
    if not uses_replay(c["arm"]) and int(c["replay_per_task"]) != 0:
        raise SystemExit(f"{c['arm']} stores no replay; set replay_per_task: 0")
    merge_alpha(c.get("merge_alpha"), 2)  # validates; absent = off (the seq5 configs)
    return c


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--stage", type=int, required=True)
    a = ap.parse_args()
    c = load_cfg(a.config)
    seq = [int(x) for x in c["sequence"]]
    k = a.stage
    if not 2 <= k <= len(seq):
        raise SystemExit(f"stage must be in 2..{len(seq)}")
    run = Path(a.run)
    sdir = run / f"stage{k}"
    if (sdir / "done.json").exists():
        print(f"[stage] {sdir} already done"); return 0
    if sdir.exists():  # an interrupted attempt: stages are short and restart from scratch (no partial resume)
        os.rename(sdir, run / f"stage{k}.aborted.{int(time.time())}")
    sdir.mkdir(parents=True)
    (sdir / "expert_npz").mkdir()
    init_npz = Path(c["init_npz"]) if k == 2 else run / f"stage{k - 1}" / "final.npz"
    if not init_npz.exists():
        raise SystemExit(f"missing init {init_npz}")
    cur, prev = seq[k - 1], seq[: k - 1]
    tr = c["train"]
    seed = int(tr.get("seed", 0)) * 1000 + k

    import jax
    import jax.numpy as jnp
    import flax.nnx as nnx
    from flax import traverse_util
    import optax

    import openpi.models.model as _model
    import openpi.training.data_loader as _data_loader
    import openpi.training.sharding as sharding

    ecfg = load_experiment_config(ROOT / "configs/experiment.yaml")
    base_dir = ecfg.checkpoint.local_dir
    dcfg = yaml.safe_load((ROOT / "configs/datasets/processed_v1.yaml").read_text())
    ns, ver = dcfg["lerobot"]["namespace"], dcfg["version"]
    repo = lambda i: repo_ids(ns, ver, i, c["profile"])["train"]  # noqa: E731

    spec = TrainSpec.from_yaml(ROOT / c["base_spec"])
    raw = dict(spec.raw)
    raw["optim"] = dict(raw["optim"], peak_lr=float(tr["peak_lr"]), warmup_steps=int(tr["warmup_steps"]),
                        decay_steps=int(tr["steps"]), decay_lr=float(tr["decay_lr"]), ema_decay=float(tr["ema_decay"]))
    steps = int(tr["steps"])
    raw["train"] = dict(raw["train"], num_steps=steps, batch_size=int(tr["batch_size"]), val_interval=steps,
                        save_interval=min(int(tr.get("save_interval", 500)), steps))
    spec = TrainSpec.from_dict(raw)
    n_cur, n_rep = batch_plan(c["arm"], spec.batch_size, tr.get("replay_batch"))
    tc = build_train_config(spec, base_ckpt_dir=base_dir, train_repo=repo(cur), seed=seed,
                            checkpoint_base_dir=str(sdir / "unused_checkpoints"))
    tc = dataclasses.replace(tc, batch_size=n_cur, num_workers=int(tr.get("num_workers", 6)))
    train_mod = load_openpi_train_module(ROOT / "third_party/openpi")
    dc = tc.data.create(tc.assets_dirs, tc.model)
    bundled = json.loads((Path(base_dir) / "assets" / ASSET_ID / "norm_stats.json").read_text())["norm_stats"]
    if dc.norm_stats is None or not norm_stats_equal(dc.norm_stats, bundled):
        raise GateFailure("norm stats differ from the base checkpoint's bundled stats")

    mesh = sharding.make_mesh(tc.fsdp_devices)
    data_sh = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(sharding.DATA_AXIS))
    rng = jax.random.key(seed)
    train_rng, init_rng = jax.random.split(rng)
    state, state_sh = train_mod.init_train_state(tc, init_rng, mesh, resume=False)

    # Student init: base pi05_libero with the expert leaves from init_npz (fp32 masters).
    init = load_expert_npz(init_npz)
    pure = state.params.to_pure_dict()
    flat = traverse_util.flatten_dict(pure, sep="/")
    trainable = set(traverse_util.flatten_dict(state.params.filter(tc.trainable_filter).to_pure_dict(), sep="/"))
    if set(init) != trainable:
        raise GateFailure(f"init npz leaves != trainable leaves ({len(init)} vs {len(trainable)})")
    for key, v in init.items():
        if tuple(v.shape) != tuple(flat[key].shape):
            raise GateFailure(f"shape mismatch {key}")
        flat[key] = jnp.asarray(v, flat[key].dtype)
    params = state.params
    params.replace_by_pure_dict(traverse_util.unflatten_dict(flat, sep="/"))
    params = jax.device_put(params, state_sh.params)
    state = dataclasses.replace(state, params=params, ema_params=jax.tree.map(jnp.copy, params) if state.ema_decay is not None else None,
                                opt_state=state.tx.init(params.filter(tc.trainable_filter)))
    model0 = nnx.merge(state.model_def, state.params)

    # Distillation sources (stacked expert states) and their slots.
    def expert_state_from(npz):
        leaves = load_expert_npz(npz)
        _, ex, _ = nnx.split(model0, tc.trainable_filter, ...)
        f = traverse_util.flatten_dict(ex.to_pure_dict(), sep="/")
        if set(f) != set(leaves):
            raise GateFailure(f"{npz}: leaves differ from the model's expert leaves")
        ex.replace_by_pure_dict(traverse_util.unflatten_dict({q: jnp.asarray(leaves[q], f[q].dtype) for q in f}, sep="/"))
        return jax.device_put(ex, jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec()))

    sources, slot = [], {}
    if needs_teachers(c["arm"]):
        # opd0 never distils current samples (w_dist = 0 there), so its current-task teacher is not loaded.
        for i in (prev if c["arm"] == "opd0" else prev + [cur]):
            slot[i] = len(sources); sources.append(expert_state_from(c["teachers"][i]))
    elif c["arm"] in ("lwf", "lwf0"):
        slot = {i: 0 for i in prev}; sources.append(expert_state_from(init_npz))
    sources = tuple(sources)
    cur_slot = slot.get(cur, 0)

    # Replay store: M frames per earlier task, transformed exactly as training batches, kept on the host.
    rep_obs, rep_act, rep_slot, manifest = [], [], [], {"replay_per_task": int(c["replay_per_task"]), "tasks": {}}
    if uses_replay(c["arm"]):
        for i in prev:
            tci = dataclasses.replace(tc, data=dataclasses.replace(tc.data, repo_id=repo(i)))
            dci = tci.data.create(tci.assets_dirs, tci.model)
            ds = _data_loader.transform_dataset(_data_loader.create_torch_dataset(dci, tci.model.action_horizon, tci.model), dci)
            idx = sample_replay_indices(len(ds), int(c["replay_per_task"]), seed=int(c.get("replay_seed", 0)) * 1000 + i)
            for j in idx:
                item = ds[int(j)]
                rep_act.append(np.asarray(item.pop("actions")))
                rep_obs.append(item)
                rep_slot.append(slot.get(i, 0))
            manifest["tasks"][f"t{i:03d}"] = {"repo": repo(i), "frames": len(ds), "indices": idx.tolist()}
        rep_act = np.stack(rep_act)
        rep_obs = jax.tree.map(lambda *xs: np.stack([np.asarray(x) for x in xs]), *rep_obs)
    # opd0 / lwf0: only the earlier tasks' instructions are kept (tokenized exactly as their datasets do), no frames.
    swap_tok, swap_tasks = {}, []
    if uses_swap(c["arm"]):
        for i in prev:
            tci = dataclasses.replace(tc, data=dataclasses.replace(tc.data, repo_id=repo(i)))
            dci = tci.data.create(tci.assets_dirs, tci.model)
            item = _data_loader.transform_dataset(_data_loader.create_torch_dataset(dci, tci.model.action_horizon, tci.model), dci)[0]
            swap_tok[i] = {q: np.asarray(item[q]) for q in ("tokenized_prompt", "tokenized_prompt_mask")}
        swap_tasks = list(prev)
        manifest["swap_tasks"] = [f"t{i:03d}" for i in prev]
    (sdir / "replay_manifest.json").write_text(json.dumps(manifest))

    loader = _data_loader.create_data_loader(tc, sharding=data_sh, shuffle=True)
    data_iter = iter(loader)
    loss_fn = make_loss_fn(tc.trainable_filter)

    def step_fn(state, rng, obs, act, w_bc, w_dist, tidx, sources):
        model = nnx.merge(state.model_def, state.params)
        model.train()
        r = jax.random.fold_in(rng, state.step)
        diff = nnx.DiffState(0, tc.trainable_filter)
        (loss, aux), grads = nnx.value_and_grad(loss_fn, argnums=diff, has_aux=True)(
            model, r, obs, act, w_bc, w_dist, tidx, sources)
        p = state.params.filter(tc.trainable_filter)
        updates, opt = state.tx.update(grads, state.opt_state, p)
        nnx.update(model, optax.apply_updates(p, updates))
        newp = nnx.state(model)
        ns_ = dataclasses.replace(state, step=state.step + 1, params=newp, opt_state=opt)
        if state.ema_decay is not None:
            ns_ = dataclasses.replace(ns_, ema_params=jax.tree.map(
                lambda o, n: state.ema_decay * o + (1 - state.ema_decay) * n, state.ema_params, newp))
        return ns_, {"loss": loss, "grad_norm": optax.global_norm(grads), **aux}

    pstep = jax.jit(step_fn, donate_argnums=(0,))
    lr_fn = tc.lr_schedule.create()
    r_np = np.random.default_rng(seed)

    def export(step, final=False):
        ps = state.ema_params if state.ema_params is not None else state.params
        f = traverse_util.flatten_dict(ps.filter(tc.trainable_filter).to_pure_dict(), sep="/")
        out = {q.replace("/", "__"): np.asarray(jax.device_get(v), np.float32) for q, v in f.items()}
        dst = sdir / ("final.npz" if final else f"expert_npz/expert_{step:05d}.npz")
        tmp = dst.with_name("." + dst.name + ".partial.npz")
        np.savez(tmp, **out)
        os.replace(tmp, dst)

    hist = (sdir / "history.jsonl").open("a")
    t_start = time.time()
    for step in range(spec.num_steps):
        t0 = time.time()
        obs, act = next(data_iter)
        if n_rep and uses_swap(c["arm"]):
            js = [swap_tasks[q] for q in r_np.integers(0, len(swap_tasks), size=n_rep)]
            so = jax.tree.map(lambda x: x[:n_rep], obs)
            so = dataclasses.replace(
                so, tokenized_prompt=jnp.asarray(np.stack([swap_tok[j]["tokenized_prompt"] for j in js])),
                tokenized_prompt_mask=jnp.asarray(np.stack([swap_tok[j]["tokenized_prompt_mask"] for j in js])))
            obs = jax.tree.map(lambda x, y: jnp.concatenate([x, y], 0), obs, so)
            act = jnp.concatenate([act, act[:n_rep]], 0)
            slots = [slot[j] for j in js]
        elif n_rep:
            pick = r_np.integers(0, len(rep_act), size=n_rep)
            ro = _model.Observation.from_dict(jax.tree.map(lambda x: x[pick], rep_obs))
            ra = rep_act[pick]
            obs = jax.tree.map(lambda x, y: jnp.concatenate([x, jnp.asarray(y)], 0), obs, ro)
            act = jnp.concatenate([act, jnp.asarray(ra)], 0)
            slots = [rep_slot[j] for j in pick]
        else:
            slots = []
        w_bc, w_dist, tidx = per_sample_weights(c["arm"], float(c["lam"]), n_cur, slots, cur_slot)
        with sharding.set_mesh(mesh):
            state, info = pstep(state, train_rng, obs, act, jnp.asarray(w_bc), jnp.asarray(w_dist), jnp.asarray(tidx), sources)
        info = jax.device_get(info)
        bc_b, dist_b = np.asarray(info.pop("bc_b")), np.asarray(info.pop("dist_b"))
        info = {q: float(v) for q, v in info.items()}
        info["bc_unweighted_cur"] = float(bc_b[:n_cur].mean())
        info["dist_unweighted_cur"] = float(dist_b[:n_cur].mean())
        if n_rep:
            info["bc_unweighted_rep"] = float(bc_b[n_cur:].mean())
            info["dist_unweighted_rep"] = float(dist_b[n_cur:].mean())
        if not all(np.isfinite(v) for v in info.values()):
            raise GateFailure(f"non-finite at step {step}: {info}")
        hist.write(json.dumps({"step": step, "completed_steps": step + 1, "step_time_s": round(time.time() - t0, 4),
                               "lr": float(lr_fn(step)), **info}) + "\n")
        hist.flush()
        if (step + 1) % int(tr.get("save_interval", 500)) == 0 and step + 1 < spec.num_steps:
            export(step + 1)  # intermediate exports only; the last step is written once, as final.npz
    alpha = merge_alpha(c.get("merge_alpha"), k)
    if alpha is None:
        export(spec.num_steps, final=True)
    else:  # merge-then-continue: final = (1 - alpha) * init + alpha * trained EMA; the next stage starts from final
        ps = state.ema_params if state.ema_params is not None else state.params
        f = traverse_util.flatten_dict(ps.filter(tc.trainable_filter).to_pure_dict(), sep="/")
        trained = {q: np.asarray(jax.device_get(v), np.float32) for q, v in f.items()}
        for name, d in (("trained.npz", trained), ("final.npz", interpolate(init, trained, alpha))):
            tmp = sdir / ("." + name + ".partial.npz")
            np.savez(tmp, **{q.replace("/", "__"): v for q, v in d.items()})
            os.replace(tmp, sdir / name)
    (sdir / "done.json").write_text(json.dumps({
        "merge_alpha": alpha,
        "stage": k, "task": cur, "prev": prev, "arm": c["arm"], "lam": c["lam"], "replay_per_task": c["replay_per_task"],
        "batch": [n_cur, n_rep], "steps": spec.num_steps, "init": str(init_npz), "init_sha256": sha_file(init_npz),
        "teachers": {f"t{i:03d}": str(c["teachers"][i]) for i in slot} if needs_teachers(c["arm"]) else None,
        "seconds": round(time.time() - t_start, 1)}, indent=1))
    print(f"[stage] done {sdir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
