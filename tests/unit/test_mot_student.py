import numpy as np
import pytest

from clvla.mot_student import (arm_weights, batch_plan, is_expert_leaf, per_sample_weights, sample_replay_indices,
                               uses_replay)


def test_arm_weights():
    assert arm_weights("seqbc", 1.0) == ((1.0, 0.0), (0.0, 0.0))
    assert arm_weights("er", 1.0) == ((1.0, 0.0), (1.0, 0.0))
    assert arm_weights("opd", 0.5) == ((1.0, 0.5), (0.0, 0.5))
    assert arm_weights("lwf", 2.0) == ((1.0, 0.0), (0.0, 2.0))
    with pytest.raises(ValueError):
        arm_weights("nope", 1.0)
    assert not uses_replay("seqbc") and uses_replay("er")


def test_batch_plan_and_weights():
    assert batch_plan("seqbc", 32) == (32, 0)
    assert batch_plan("opd", 32) == (16, 16)
    assert batch_plan("opd0", 32) == (16, 16)
    assert batch_plan("er", 32, 16) == (32, 16) and batch_plan("seqbc", 32, 16) == (32, 0)
    assert arm_weights("opd0", 1.0) == ((1.0, 0.0), (0.0, 1.0))
    from clvla.mot_student import needs_teachers, uses_swap
    assert uses_swap("opd0") and not uses_replay("opd0") and needs_teachers("opd0") and not needs_teachers("lwf")
    assert arm_weights("lwf0", 0.5) == ((1.0, 0.0), (0.0, 0.5)) and batch_plan("lwf0", 32, 16) == (32, 16)
    assert uses_swap("lwf0") and not uses_replay("lwf0") and not needs_teachers("lwf0")
    w_bc, w_dist, idx = per_sample_weights("opd", 1.0, 2, [0, 1, 0], cur_slot=2)
    assert w_bc.tolist() == [1, 1, 0, 0, 0] and w_dist.tolist() == [1, 1, 1, 1, 1] and idx.tolist() == [2, 2, 0, 1, 0]


def test_replay_indices_fixed_and_distinct():
    a = sample_replay_indices(500, 100, seed=3)
    assert len(set(a.tolist())) == 100 and np.array_equal(a, sample_replay_indices(500, 100, seed=3))
    assert not np.array_equal(a, sample_replay_indices(500, 100, seed=4))
    with pytest.raises(ValueError):
        sample_replay_indices(5, 10, seed=0)
    small, big = set(sample_replay_indices(500, 10, seed=3).tolist()), set(sample_replay_indices(500, 100, seed=3).tolist())
    assert small <= big


def test_is_expert_leaf():
    assert is_expert_leaf("PaliGemma/llm/layers/attn/q_einsum_1/w")
    assert is_expert_leaf("action_out_proj/kernel")
    assert not is_expert_leaf("PaliGemma/llm/layers/attn/q_einsum/w")
    assert not is_expert_leaf("PaliGemma/img/embedding/kernel")


@pytest.fixture(scope="module")
def tiny():
    jax = pytest.importorskip("jax")
    import flax.nnx as nnx

    import openpi.models.pi0_config as pi0_config
    import openpi.shared.nnx_utils as nnx_utils

    cfg = pi0_config.Pi0Config(pi05=True, paligemma_variant="dummy", action_expert_variant="dummy", action_horizon=10)
    model = cfg.create(jax.random.key(0))
    freeze = nnx.All(nnx.Param, nnx.Any(nnx_utils.PathRegex(".*PaliGemma/img.*"),
                                        nnx.All(nnx_utils.PathRegex(".*llm.*"), nnx.Not(nnx_utils.PathRegex(".*llm.*_1.*")))))
    expert = nnx.All(nnx.Param, nnx.Not(freeze))
    obs, act = cfg.fake_obs(4), cfg.fake_act(4)
    return jax, nnx, model, expert, obs, act


def test_expert_filter_matches_leaf_rule(tiny):
    jax, nnx, model, expert, _, _ = tiny
    from flax import traverse_util

    _, ex, rest = nnx.split(model, expert, ...)
    ek = traverse_util.flatten_dict(ex.to_pure_dict(), sep="/")
    assert ek and all(is_expert_leaf(k) for k in ek)
    rk = traverse_util.flatten_dict(nnx.state(model, nnx.Param).to_pure_dict(), sep="/")
    assert {k for k in rk if is_expert_leaf(k)} == set(ek)


def test_all_bc_equals_openpi_compute_loss(tiny):
    jax, nnx, model, expert, obs, act = tiny
    import jax.numpy as jnp

    from clvla.mot_student import make_loss_fn

    loss_fn = make_loss_fn(expert)
    rng = jax.random.key(5)
    ones, zeros = jnp.ones(4), jnp.zeros(4)
    ours, _ = loss_fn(model, rng, obs, act, ones, zeros, jnp.zeros(4, jnp.int32), ())
    ref = jnp.mean(model.compute_loss(rng, obs, act, train=True))
    np.testing.assert_allclose(np.asarray(ours), np.asarray(ref), rtol=2e-3, atol=1e-5)


def test_distill_to_self_is_zero_and_grads_only_on_expert(tiny):
    jax, nnx, model, expert, obs, act = tiny
    import jax.numpy as jnp
    from flax import traverse_util

    from clvla.mot_student import make_loss_fn

    loss_fn = make_loss_fn(expert)
    _, ex_self, _ = nnx.split(model, expert, ...)
    ex_other = jax.tree.map(lambda v: v + 0.05, ex_self)
    rng = jax.random.key(1)
    zeros, ones = jnp.zeros(4), jnp.ones(4)
    same, aux = loss_fn(model, rng, obs, act, zeros, ones, jnp.zeros(4, jnp.int32), (ex_self,))
    assert float(same) < 1e-6 and float(aux["dist"]) < 1e-6
    diff, _ = loss_fn(model, rng, obs, act, zeros, ones, jnp.array([1, 1, 0, 0], jnp.int32), (ex_self, ex_other))
    assert float(diff) > 1e-6

    def f(m):
        return loss_fn(m, rng, obs, act, ones, ones, jnp.array([1, 1, 1, 1], jnp.int32), (ex_self, ex_other))[0]

    grads = nnx.grad(f, argnums=nnx.DiffState(0, expert))(model)
    g = traverse_util.flatten_dict(grads.to_pure_dict(), sep="/")
    assert g and all(is_expert_leaf(k) for k in g)
    assert any(float(jnp.abs(v).sum()) > 0 for v in g.values())


def test_bc_and_distill_have_the_same_scale(tiny):
    """A constant per-dim velocity error e on the 7 real dims gives the same loss through either term."""
    jax, nnx, model, expert, obs, act = tiny
    import jax.numpy as jnp

    from clvla.mot_student import make_loss_fn

    loss_fn = make_loss_fn(expert)
    _, ex, _ = nnx.split(model, expert, ...)
    # Shift action_out_proj's bias on dims 0-6 by e: the teacher's velocity differs from the student's by exactly e there.
    e = 0.3

    def shift(path, v):
        keys = "/".join(str(getattr(p, "key", p)) for p in path)
        if "action_out_proj" in keys and "bias" in keys:
            return v.at[:7].add(e)
        return v

    ex_shift = jax.tree_util.tree_map_with_path(shift, ex)
    rng = jax.random.key(2)
    zeros, ones = jnp.zeros(4), jnp.ones(4)
    dist, _ = loss_fn(model, rng, obs, act, zeros, ones, jnp.zeros(4, jnp.int32), (ex_shift,))
    expected = 7 * e * e / model.action_dim  # BC-style mean over all dims of an error e on 7 of them
    np.testing.assert_allclose(float(dist), expected, rtol=1e-3)
