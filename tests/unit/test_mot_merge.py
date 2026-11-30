import numpy as np
import pytest

from clvla.mot_merge import (diagnostics, interpolate, merge_alpha, merge_magmax, merge_ta, merge_ties,
                             ties_thresholds, to_bf16_bits)


def _p(*vals):
    return {"a/w": np.array(vals[:2], np.float32), "b/w": np.array(vals[2:], np.float32)}


BASE = _p(1, 1, 1, 1)


def test_ta_average_and_identity():
    e1, e2 = _p(2, 1, 1, 3), _p(0, 1, 3, 1)
    m = merge_ta(BASE, [e1, e2], 0.5)
    assert m["a/w"].tolist() == [1, 1] and m["b/w"].tolist() == [2, 2]
    one = merge_ta(BASE, [e1], 1.0)
    assert all(np.array_equal(one[k], e1[k]) for k in e1)
    with pytest.raises(ValueError):
        merge_ta(BASE, [{"a/w": np.zeros(2, np.float32)}], 1.0)


def test_ties_trim_elect_mean():
    # taus: e1 = [4, 0.1, -1, 0], e2 = [2, -3, 1, 0.2]; keep 0.5 -> e1 keeps {4, -1}, e2 keeps {2, -3}
    e1 = _p(5, 1.1, 0, 1)
    e2 = _p(3, -2, 2, 1.2)
    assert ties_thresholds(BASE, [e1, e2], 0.5) == pytest.approx([1.0, 2.0])
    m = merge_ties(BASE, [e1, e2], keep=0.5, lam=1.0)
    # coord0: both +, mean 3; coord1: only e2 -3; coord2: e1 -1 kept, e2 1 trimmed -> -1; coord3: none -> 0
    assert m["a/w"].tolist() == pytest.approx([4, -2]) and m["b/w"].tolist() == pytest.approx([0, 1])


def test_ties_sign_election_drops_minority():
    e1, e2, e3 = _p(3, 1, 1, 1), _p(3, 1, 1, 1), _p(-4, 1, 1, 1)  # taus at coord0: 2, 2, -5 -> sum -1 -> sign -
    m = merge_ties(BASE, [e1, e2, e3], keep=1.0, lam=1.0)
    assert m["a/w"][0] == pytest.approx(1 - 5)


def test_magmax():
    e1, e2 = _p(3, 0, 1, 1), _p(-2, 1.5, 1, 1)  # taus coord0 2 vs -3 -> -3; coord1 -1 vs 0.5 -> -1; ties -> first
    m = merge_magmax(BASE, [e1, e2], lam=1.0)
    assert m["a/w"].tolist() == pytest.approx([-2, 0]) and m["b/w"].tolist() == [1, 1]


def test_interpolate_and_alpha():
    a, b = _p(0, 0, 0, 0), _p(2, 4, 6, 8)
    m = interpolate(a, b, 0.25)
    assert m["a/w"].tolist() == [0.5, 1] and m["b/w"].tolist() == [1.5, 2]
    assert merge_alpha(None, 3) is None and merge_alpha(0.5, 3) == 0.5 and merge_alpha("1/k", 4) == 0.25
    with pytest.raises(ValueError):
        merge_alpha("half", 2)
    with pytest.raises(ValueError):
        merge_alpha(0, 2)


def test_bf16_bits_and_diagnostics():
    x = np.array([1.0, 1.0 + 2 ** -10, 1.0 + 2 ** -7, -2.0], np.float32)
    bits = to_bf16_bits(x)
    assert bits[0] == bits[1] and bits[2] != bits[0] and bits[3] == 0xC000
    e1, e2 = _p(2, 1, 1, 1 + 2 ** -10), _p(0, 1, 1, 1)
    m = merge_ta(BASE, [e1, e2], 1.0)
    d = diagnostics(BASE, [e1, e2], m)
    assert d["coords"] == 4 and d["sign_conflict_frac"] == 0.25
    assert d["bf16_erased_frac"] == pytest.approx(1.0)  # coord0 cancels to base exactly; only coord3 moved, erased
    assert d["cosine"][0][1] == pytest.approx(-1 / np.sqrt(1 + 2 ** -20), rel=1e-5)
