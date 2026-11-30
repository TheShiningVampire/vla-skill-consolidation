"""Weight merging of MoT experts (flat '/'-keyed fp32 dicts of the expert leaves, as `load_expert_npz` returns).

All experts and the base share the same leaf set. A task vector is tau_i = theta_i - theta_0. Every rule returns
theta_0 + merged tau in fp32; serving casts the result to bf16 (scripts/opd_lora_student.build_student_model).

- ta:       theta_0 + lam * sum_i tau_i                      (Task Arithmetic, arXiv 2212.04089; lam = 1/k is the average)
- ties:     trim each tau to its top `keep` fraction by |value| over ALL its leaves, elect a sign per coordinate from the
            sum of the trimmed taus, average the trimmed entries that agree with it, scale by lam (arXiv 2306.01708)
- magmax:   per coordinate, the tau entry of largest |value| (ties -> earliest task), scaled by lam (arXiv 2407.06322)
- interpolate(a, b, alpha) = (1 - alpha) * a + alpha * b    (merge-then-continue, one step)
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Union

import numpy as np

Params = Dict[str, np.ndarray]


def _check(base: Params, experts: Sequence[Params]) -> None:
    if not experts:
        raise ValueError("no experts")
    for i, e in enumerate(experts):
        if set(e) != set(base):
            raise ValueError(f"expert {i} leaves differ from the base's")
        for k in base:
            if e[k].shape != base[k].shape:
                raise ValueError(f"expert {i} shape mismatch at {k}")


def task_vector(base: Params, expert: Params) -> Params:
    return {k: expert[k].astype(np.float32) - base[k].astype(np.float32) for k in base}


def merge_ta(base: Params, experts: Sequence[Params], lam: float) -> Params:
    _check(base, experts)
    out = {}
    for k in base:
        b = base[k].astype(np.float32)
        s = np.zeros_like(b)
        for e in experts:
            s += e[k].astype(np.float32) - b
        out[k] = b + np.float32(lam) * s
    return out


def ties_thresholds(base: Params, experts: Sequence[Params], keep: float) -> List[float]:
    """Per expert, the |tau| value at its top-`keep` quantile over all leaves; entries with |tau| >= it are kept."""
    if not 0 < keep <= 1:
        raise ValueError("keep must be in (0, 1]")
    ths = []
    for e in experts:
        a = np.concatenate([np.abs(e[k].astype(np.float32) - base[k].astype(np.float32)).ravel() for k in base])
        n_keep = max(1, int(round(keep * a.size)))
        ths.append(float(np.partition(a, a.size - n_keep)[a.size - n_keep]))
        del a
    return ths


def merge_ties(base: Params, experts: Sequence[Params], keep: float = 0.2, lam: float = 1.0) -> Params:
    _check(base, experts)
    ths = ties_thresholds(base, experts, keep)
    out = {}
    for k in base:
        b = base[k].astype(np.float32)
        taus = np.stack([e[k].astype(np.float32) - b for e in experts])
        for i, t in enumerate(ths):
            taus[i][np.abs(taus[i]) < t] = 0.0
        sign = np.sign(taus.sum(0))
        agree = (np.sign(taus) == sign) & (taus != 0)
        cnt = agree.sum(0)
        tot = np.where(agree, taus, 0.0).sum(0)
        out[k] = b + np.float32(lam) * np.where(cnt > 0, tot / np.maximum(cnt, 1), 0.0).astype(np.float32)
    return out


def merge_magmax(base: Params, experts: Sequence[Params], lam: float = 1.0) -> Params:
    _check(base, experts)
    out = {}
    for k in base:
        b = base[k].astype(np.float32)
        taus = np.stack([e[k].astype(np.float32) - b for e in experts])
        idx = np.argmax(np.abs(taus), axis=0)  # first maximum on ties
        pick = np.take_along_axis(taus, idx[None], axis=0)[0]
        out[k] = b + np.float32(lam) * pick
    return out


def interpolate(a: Params, b: Params, alpha: float) -> Params:
    if set(a) != set(b):
        raise ValueError("leaf sets differ")
    if not 0 <= alpha <= 1:
        raise ValueError("alpha must be in [0, 1]")
    al = np.float32(alpha)
    return {k: (np.float32(1) - al) * a[k].astype(np.float32) + al * b[k].astype(np.float32) for k in a}


def merge_alpha(spec: Union[None, float, str], stage: int) -> Union[None, float]:
    """Config value `merge_alpha` -> the alpha for stage k: None (off), a number in (0, 1], or '1/k'."""
    if spec is None:
        return None
    if isinstance(spec, str):
        if spec.strip() != "1/k":
            raise ValueError(f"merge_alpha must be a number or '1/k', got {spec!r}")
        return 1.0 / stage
    a = float(spec)
    if not 0 < a <= 1:
        raise ValueError("merge_alpha must be in (0, 1]")
    return a


def to_bf16_bits(x: np.ndarray) -> np.ndarray:
    """Round-to-nearest-even fp32 -> bf16, returned as the uint16 bit pattern (no ml_dtypes dependency)."""
    u = np.ascontiguousarray(x, np.float32).view(np.uint32)
    return ((u + np.uint32(0x7FFF) + ((u >> 16) & 1)) >> 16).astype(np.uint16)


def diagnostics(base: Params, experts: Sequence[Params], merged: Params, heads=("action_in_proj/", "action_out_proj/",
                "time_mlp_in/", "time_mlp_out/")) -> dict:
    """Task-vector norms (all / action interface / blocks), pairwise cosines, the fraction of coordinates where the
    nonzero taus disagree in sign, the merged tau's norm, and the bf16-erased fraction: among coordinates where the fp32
    merge moved away from the base, the share whose bf16 value equals the base's bf16 value."""
    n = len(experts)
    sq = np.zeros((n, 3))
    dots = np.zeros((n, n))
    conflict = moved = erased = total = 0
    msq = 0.0
    for k in base:
        b = base[k].astype(np.float32)
        taus = np.stack([e[k].astype(np.float32) - b for e in experts]).reshape(n, -1)
        g = 1 if k.startswith(tuple(heads)) else 2
        s = np.einsum("ij,ij->i", taus, taus, dtype=np.float64)
        sq[:, 0] += s
        sq[:, g] += s
        dots += (taus @ taus.T).astype(np.float64)
        sg = np.sign(taus)
        conflict += int(((sg > 0).any(0) & (sg < 0).any(0)).sum())
        total += taus.shape[1]
        m = merged[k].astype(np.float32)
        d = (m - b).ravel()
        msq += float((d.astype(np.float64) ** 2).sum())
        mv = d != 0
        moved += int(mv.sum())
        erased += int((mv & (to_bf16_bits(m).ravel() == to_bf16_bits(b).ravel())).sum())
    nrm = np.sqrt(dots.diagonal())
    return {
        "tau_norm": np.sqrt(sq[:, 0]).round(4).tolist(),
        "tau_norm_interface": np.sqrt(sq[:, 1]).round(4).tolist(),
        "tau_norm_blocks": np.sqrt(sq[:, 2]).round(4).tolist(),
        "cosine": (dots / np.outer(nrm, nrm)).round(4).tolist(),
        "sign_conflict_frac": conflict / total,
        "merged_tau_norm": round(float(np.sqrt(msq)), 4),
        "bf16_erased_frac": erased / max(moved, 1),
        "coords": total,
    }
