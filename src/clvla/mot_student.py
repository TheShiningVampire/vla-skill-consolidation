"""Continual MoT student: one jitted loss that covers sequential BC, experience replay (ER), offline velocity
distillation from frozen MoT teachers (OPD during BC) and LwF-style distillation from the previous student.

Every sample of a batch carries three numbers:
  w_bc[b]    weight of the flow-matching BC term  ||v_s(x_t, t) - (eps - a)||^2   (OpenPI compute_loss, all 32 dims)
  w_dist[b]  weight of the distillation term      ||v_s(x_t, t) - sg[v_T(x_t, t)]||^2  (real action dims only, summed
             and divided by all 32 dims, so one unit of per-dim error weighs the same as in the BC term)
  teacher[b] which frozen expert gives v_T (index into the stacked teacher list; ignored when w_dist[b] == 0)
x_t = t * eps + (1 - t) * a with t ~ Beta(1.5, 1) * 0.999 + 0.001 and a the stored demo action chunk, as OpenPI.
The prefix (SigLIP + Gemma 2B, frozen) is run once per batch; the student and each teacher expert reuse its KV cache.
With w_bc = 1, w_dist = 0 everywhere the loss equals OpenPI's `Pi0.compute_loss` mean for the same rng (tested).
Arms (per-sample weights for current-task samples / replay samples):
  seqbc:  current (1, 0)                     no replay
  er:     current (1, 0),       replay (1, 0)
  opd:    current (1, lam),     replay (0, lam)   teacher = task's frozen MoT teacher
  lwf:    current (1, 0),       replay (0, lam)   teacher = previous-stage student
  opd0:   current (1, 0),       swapped (0, lam)  no stored old data: copies of current-task observations with an
                                                  earlier task's instruction, target = that task's frozen teacher
  lwf0:   current (1, 0),       swapped (0, lam)  as opd0 but target = previous-stage student (control: is it the old
                                                  teachers' knowledge or any "stay close to before" target?)
"""

from __future__ import annotations

from typing import Dict, Sequence, Tuple

import numpy as np

HEADS = ("action_in_proj/", "action_out_proj/", "time_mlp_in/", "time_mlp_out/")
ARMS = ("seqbc", "er", "opd", "lwf", "opd0", "lwf0")
ACTION_DIM_REAL = 7


def is_expert_leaf(key: str) -> bool:
    """Action expert (`_1` modules of the shared LLM), action projections and time MLP: what a MoT expert owns."""
    if key.startswith(HEADS):
        return True
    return "/llm/" in key and "_1" in key.split("/llm/", 1)[1]


def arm_weights(arm: str, lam: float) -> Tuple[Tuple[float, float], Tuple[float, float]]:
    """((w_bc, w_dist) for current-task samples, (w_bc, w_dist) for replay samples)."""
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm!r}")
    if lam < 0:
        raise ValueError("lam must be >= 0")
    return {"seqbc": ((1.0, 0.0), (0.0, 0.0)), "er": ((1.0, 0.0), (1.0, 0.0)),
            "opd": ((1.0, lam), (0.0, lam)), "lwf": ((1.0, 0.0), (0.0, lam)),
            "opd0": ((1.0, 0.0), (0.0, lam)), "lwf0": ((1.0, 0.0), (0.0, lam))}[arm]


def uses_replay(arm: str) -> bool:
    """Stores frames of earlier tasks."""
    return arm in ("er", "opd", "lwf")


def uses_swap(arm: str) -> bool:
    """Second half of the batch = current-task observations with an earlier task's instruction (no stored data)."""
    return arm in ("opd0", "lwf0")


def needs_teachers(arm: str) -> bool:
    return arm in ("opd", "opd0")


def load_expert_npz(path) -> Dict[str, np.ndarray]:
    """npz written by OpenPIBackend.export_expert (keys '/' -> '__'); returns flat '/'-keyed fp32 arrays."""
    z = np.load(path)
    out = {k.replace("__", "/"): np.asarray(z[k], np.float32) for k in z.files}
    bad = [k for k in out if not is_expert_leaf(k)]
    if bad:
        raise ValueError(f"{path}: non-expert leaves {bad[:3]}")
    return out


def make_loss_fn(expert_filter, action_dim_real: int = ACTION_DIM_REAL):
    """loss_fn(model, rng, obs, actions, w_bc, w_dist, teacher_idx, teacher_states) -> (scalar loss, aux).
    `expert_filter` selects the expert leaves (the trainable filter of the expert-mode config). `teacher_states` is a
    tuple of nnx.State, each holding one teacher's expert leaves with the structure of
    `nnx.split(model, expert_filter, ...)[1]`; the teacher is the student module with those leaves swapped in."""
    import einops
    import jax
    import jax.numpy as jnp
    from flax import nnx

    from openpi.models import model as _model
    from openpi.models.pi0 import make_attn_mask

    def prefix_cache(model, obs):
        prefix_tokens, prefix_mask, prefix_ar_mask = model.embed_prefix(obs)
        attn = make_attn_mask(prefix_mask, prefix_ar_mask)
        positions = jnp.cumsum(prefix_mask, axis=1) - 1
        _, kv_cache = model.PaliGemma.llm([prefix_tokens, None], mask=attn, positions=positions)
        return prefix_tokens, prefix_mask, kv_cache

    def velocity(model, obs, prefix_mask, kv_cache, x_t, time):
        suffix_tokens, suffix_mask, suffix_ar_mask, adarms_cond = model.embed_suffix(obs, x_t, time)
        suffix_attn = make_attn_mask(suffix_mask, suffix_ar_mask)
        prefix_attn = einops.repeat(prefix_mask, "b p -> b s p", s=suffix_tokens.shape[1])
        full = jnp.concatenate([prefix_attn, suffix_attn], axis=-1)
        positions = jnp.sum(prefix_mask, axis=-1)[:, None] + jnp.cumsum(suffix_mask, axis=-1) - 1
        (_, suffix_out), _ = model.PaliGemma.llm([None, suffix_tokens], mask=full, positions=positions,
                                                 kv_cache=kv_cache, adarms_cond=[None, adarms_cond])
        return model.action_out_proj(suffix_out[:, -model.action_horizon:])

    def loss_fn(model, rng, observation, actions, w_bc, w_dist, teacher_idx, teacher_states):
        # Same rng use as Pi0.compute_loss, so the all-BC case reproduces it.
        preprocess_rng, noise_rng, time_rng = jax.random.split(rng, 3)
        obs = _model.preprocess_observation(preprocess_rng, observation, train=True)
        batch_shape = actions.shape[:-2]
        noise = jax.random.normal(noise_rng, actions.shape)
        time = jax.random.beta(time_rng, 1.5, 1, batch_shape) * 0.999 + 0.001
        te = time[..., None, None]
        x_t = te * noise + (1 - te) * actions
        u_t = noise - actions

        _, prefix_mask, kv_cache = prefix_cache(model, obs)
        kv_cache = jax.tree.map(jax.lax.stop_gradient, kv_cache)
        v_s = velocity(model, obs, prefix_mask, kv_cache, x_t, time)
        bc = jnp.mean(jnp.square(v_s - u_t), axis=(-1, -2))

        if teacher_states:
            graphdef, _, rest = nnx.split(model, expert_filter, ...)
            rest = jax.tree.map(jax.lax.stop_gradient, rest)
            vt = []
            for ts in teacher_states:
                teacher = nnx.merge(graphdef, ts, rest)
                vt.append(jax.lax.stop_gradient(velocity(teacher, obs, prefix_mask, kv_cache, x_t, time)))
            vt = jnp.stack(vt, axis=0)  # (K, b, h, d)
            onehot = jax.nn.one_hot(teacher_idx, len(teacher_states), dtype=vt.dtype)  # (b, K)
            v_t = jnp.einsum("bk,kbhd->bhd", onehot, vt)
            sq = jnp.square(v_s[..., :action_dim_real] - v_t[..., :action_dim_real])
            dist = jnp.sum(sq, axis=-1).mean(axis=-1) / v_s.shape[-1]  # same per-dim scale as `bc`
        else:
            dist = jnp.zeros_like(bc)
        per = w_bc * bc + w_dist * dist
        loss = jnp.mean(per)
        aux = {"bc": _masked_mean(bc, w_bc > 0), "dist": _masked_mean(dist, w_dist > 0), "bc_b": bc, "dist_b": dist}
        return loss, aux

    def _masked_mean(x, m):
        m = m.astype(x.dtype)
        return jnp.sum(x * m) / jnp.maximum(jnp.sum(m), 1.0)

    return loss_fn


def sample_replay_indices(n_frames: int, m: int, seed: int) -> np.ndarray:
    """M distinct frame indices of a task's train dataset: the first M of one seeded permutation, so smaller budgets
    are subsets of larger ones (sorted, for a stable manifest)."""
    if m > n_frames:
        raise ValueError(f"replay budget {m} > {n_frames} train frames")
    return np.sort(np.random.default_rng(seed).permutation(n_frames)[:m])


def batch_plan(arm: str, batch_size: int, extra: int = None) -> Tuple[int, int]:
    """(current, second-half) samples per batch. Default (pilot): batch_size split 1:1 when the arm replays or swaps,
    else all current. With `extra`: batch_size current samples plus `extra` replay/swapped samples."""
    second = uses_replay(arm) or uses_swap(arm)
    if extra is not None:
        return (batch_size, int(extra)) if second else (batch_size, 0)
    if batch_size % 2:
        raise ValueError("batch_size must be even")
    return (batch_size // 2, batch_size // 2) if second else (batch_size, 0)


def per_sample_weights(arm: str, lam: float, n_cur: int, replay_task_slots: Sequence[int], cur_slot: int):
    """Arrays (w_bc, w_dist, teacher_idx) for a batch laid out as [current..., replay...].
    `replay_task_slots[i]` is the teacher slot of replay sample i; `cur_slot` the slot of the current task's teacher."""
    (cb, cd), (rb, rd) = arm_weights(arm, lam)
    n_rep = len(replay_task_slots)
    w_bc = np.array([cb] * n_cur + [rb] * n_rep, np.float32)
    w_dist = np.array([cd] * n_cur + [rd] * n_rep, np.float32)
    idx = np.array([cur_slot] * n_cur + list(replay_task_slots), np.int32)
    return w_bc, w_dist, idx
