#!/usr/bin/env python3
"""Composable MGST v2 Rewiring Compiler & Contrastive Direction Extractor for Muse Glimmer 1.5.

Supports:
  1. MGST v2 binary format (backwards-compatible with MGST v1):
     - Up to K_MAX=8 orthonormal orthogonal-projection vectors per sublayer (attn / mlp)
     - Composed FP32 additive steering vector per sublayer (attn / mlp)
     - Sparse surgical SwiGLU MLP neuron gain/ablation edits: (neuron_idx, gain) per layer
  2. Modified Gram-Schmidt orthogonalization when stacking multiple removal directions
     (e.g. refusal + sycophancy + overthinking) so projections never double-subtract.
  3. Contrastive Activation Addition (CAA / SEAL) direction extraction with per-layer SNR
     and split-half cosine stability diagnostics from museglimmer-probe activation cubes.
  4. Direct surgical neuron masking from a glimmer-scan neuron atlas JSON.
"""

from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path
from typing import Any

import numpy as np

from glimmer_lens.audit import read_mgst

MGST_MAGIC = b"MGST"
K_MAX_PROJ = 8
K_MAX_LOREFT_RANK = 4

PHASE_PREFILL = 1
PHASE_DECODE = 2
PHASE_ALL = 3

FLAG_ATTN_PROJ = 1 << 0
FLAG_MLP_PROJ = 1 << 1
FLAG_ATTN_ADD = 1 << 2
FLAG_MLP_ADD = 1 << 3
FLAG_MLP_NEURONS = 1 << 4
FLAG_HEAD_GAINS = 1 << 5
FLAG_ATTN_COND = 1 << 6
FLAG_MLP_COND = 1 << 7
FLAG_NEURON_COND = 1 << 8
FLAG_ATTN_LOREFT = 1 << 9
FLAG_MLP_LOREFT = 1 << 10


def alphaedit_null_space_basis(
    preserve_acts: np.ndarray,
    *,
    energy_threshold: float = 0.95,
    max_rank: int = 128,
) -> np.ndarray:
    """Compute orthonormal basis U_keep [width, r] spanning preserved capabilities (AlphaEdit, arXiv:2410.02355).

    Args:
        preserve_acts: FP32/FP64 matrix [N, width] of golden-truth / core-reasoning activations.
    Returns:
        U_keep [width, r] FP64 matrix with orthonormal columns (U_keep.T @ U_keep = I).
    """
    X = np.asarray(preserve_acts, dtype=np.float64)
    if X.ndim != 2 or X.shape[0] == 0:
        raise ValueError(f"Expected 2D non-empty [N, width] activations, got {X.shape}")
    # SVD on centered or raw second-moment activations (preserve exact span of keys)
    _, s, vt = np.linalg.svd(X, full_matrices=False)
    e = s * s
    tot = float(np.sum(e))
    if tot <= 1e-18:
        return np.zeros((X.shape[1], 0), dtype=np.float64)
    cum = np.cumsum(e) / tot
    r = int(np.searchsorted(cum, energy_threshold) + 1)
    r = max(1, min(r, max_rank, vt.shape[0]))
    return vt[:r].T.copy()


def alphaedit_project(delta: np.ndarray, U_keep: np.ndarray | None) -> np.ndarray:
    """Project a vector [width] or row-matrix [k, width] into the null space (I - U_keep U_keep^T)."""
    arr = np.asarray(delta, dtype=np.float64)
    if U_keep is None or U_keep.size == 0:
        return arr.astype(np.float32)
    U = np.asarray(U_keep, dtype=np.float64)
    if arr.ndim == 1:
        proj = arr - U @ (U.T @ arr)
    elif arr.ndim == 2:
        proj = arr - (arr @ U) @ U.T
    else:
        raise ValueError(f"Expected 1D or 2D delta, got shape {arr.shape}")
    return proj.astype(np.float32)


def fit_loreft_rank_r(
    corrupt_h: np.ndarray,
    clean_h: np.ndarray,
    *,
    rank: int = 4,
    ridge: float = 1e-2,
    U_keep: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Closed-form ridge-regularized LoReFT (arXiv:2404.03592) solver in pure NumPy.

    Finds orthonormal rows R [r, width], linear map W [r, width], and bias b [r] such that:
        Phi(h) = h + R^T (W h + b - R h)
    maps corrupt_h -> clean_h inside the top-r causal difference subspace, optionally projected
    into AlphaEdit's null space (I - U_keep U_keep^T) so preserved capabilities stay invariant.
    """
    H_c = np.asarray(corrupt_h, dtype=np.float64)
    H_t = np.asarray(clean_h, dtype=np.float64)
    if H_c.ndim != 2 or H_c.shape != H_t.shape:
        raise ValueError(f"Expected matching [N, width] arrays, got {H_c.shape} vs {H_t.shape}")
    n, width = H_c.shape
    r = max(1, min(int(rank), K_MAX_LOREFT_RANK, n, width))

    diff = H_t - H_c
    if U_keep is not None and U_keep.size > 0:
        diff = diff - (diff @ U_keep) @ U_keep.T
    _, s, vt = np.linalg.svd(diff, full_matrices=False)
    if s.size == 0 or s[0] <= 1e-12:
        return np.zeros((0, width), dtype=np.float32), np.zeros((0, width), dtype=np.float32), np.zeros((0,), dtype=np.float32)
    eff_r = int(np.sum(s > 1e-6 * s[0]))
    r = max(1, min(r, eff_r))
    R = vt[:r].copy()  # [r, width] orthonormal rows
    if U_keep is not None and U_keep.size > 0:
        # Re-orthonormalize strictly inside null space (drop any vector collapsing below 1e-6 norm)
        clean_rows: list[np.ndarray] = []
        for row in R:
            v = row - U_keep @ (U_keep.T @ row)
            for q in clean_rows:
                v = v - float(np.dot(v, q)) * q
            nrm = float(np.linalg.norm(v))
            if nrm > 1e-6:
                clean_rows.append(v / nrm)
        if not clean_rows:
            return np.zeros((0, width), dtype=np.float32), np.zeros((0, width), dtype=np.float32), np.zeros((0,), dtype=np.float32)
        R = np.stack(clean_rows, axis=0)

    # Target subspace coordinates Y = H_t @ R^T  [N, r]; predict Y ~= H_c @ W^T + b
    Y = H_t @ R.T
    mu_x = H_c.mean(axis=0, keepdims=True)
    mu_y = Y.mean(axis=0, keepdims=True)
    Xc = H_c - mu_x
    Yc = Y - mu_y
    # Dual ridge solution: W^T = Xc^T (Xc Xc^T + ridge * I)^{-1} Yc (fast when N << width!)
    gram = Xc @ Xc.T + float(ridge) * np.eye(n, dtype=np.float64)
    W_T = Xc.T @ np.linalg.solve(gram, Yc)  # [width, r]
    W = W_T.T  # [r, width]
    b = (mu_y - mu_x @ W_T).reshape(-1)
    return R.astype(np.float32), W.astype(np.float32), b.astype(np.float32)


def orthogonalize_projections(
    vectors: list[np.ndarray],
    scales: list[float],
    *,
    eps: float = 1e-6,
) -> tuple[list[np.ndarray], list[float]]:
    """Modified Gram-Schmidt orthogonalization preserving priority order.

    Drops collinear / near-zero residual vectors (< eps norm after orthogonalization)
    and clamps count to K_MAX_PROJ.
    """
    if len(vectors) != len(scales):
        raise ValueError("vectors and scales must have equal length")
    basis: list[np.ndarray] = []
    out_scales: list[float] = []
    for raw_v, sc in zip(vectors, scales):
        if abs(float(sc)) < 1e-9:
            continue
        v = np.asarray(raw_v, dtype=np.float64).copy()
        n0 = float(np.linalg.norm(v))
        if n0 < eps:
            continue
        v /= n0
        for q in basis:
            v -= float(np.dot(v, q)) * q
        n1 = float(np.linalg.norm(v))
        if n1 < 1e-3:
            # Vector lies inside existing removal subspace — skip to avoid redundant/noisy basis element
            continue
        v /= n1
        basis.append(v)
        out_scales.append(float(sc))
        if len(basis) >= K_MAX_PROJ:
            break
    return [q.astype(np.float32) for q in basis], out_scales


def write_mgst_v2(
    out_path: Path,
    *,
    n_layers: int,
    width: int,
    attn_proj: list[tuple[list[np.ndarray], list[float]]] | None = None,
    mlp_proj: list[tuple[list[np.ndarray], list[float]]] | None = None,
    attn_add: list[tuple[np.ndarray | None, float]] | None = None,
    mlp_add: list[tuple[np.ndarray | None, float]] | None = None,
    mlp_neurons: list[list[tuple[int, float]]] | None = None,
) -> dict[str, Any]:
    """Write MGST v2 file with multi-rank orthogonal projections, additive steering, and neuron edits.

    Binary layout (little-endian):
      Header (20 B): magic="MGST", version=2 (u32), n_layers (u32), width (u32), flags (u32)
      Per layer l in 0..n_layers-1:
        If FLAG_ATTN_PROJ: u32 k, f32[k] scales, f32[k * width] unit vectors
        If FLAG_MLP_PROJ:  u32 k, f32[k] scales, f32[k * width] unit vectors
        If FLAG_ATTN_ADD:  f32 scale, (if scale != 0: f32[width] vec)
        If FLAG_MLP_ADD:   f32 scale, (if scale != 0: f32[width] vec)
        If FLAG_MLP_NEURONS: u32 count, count * (u32 neuron_idx, f32 gain)
    """
    has_ap = attn_proj is not None and any(len(vs) > 0 for vs, _ in attn_proj)
    has_mp = mlp_proj is not None and any(len(vs) > 0 for vs, _ in mlp_proj)
    has_aa = attn_add is not None and any(v is not None and abs(s) > 0 for v, s in attn_add)
    has_ma = mlp_add is not None and any(v is not None and abs(s) > 0 for v, s in mlp_add)
    has_ne = mlp_neurons is not None and any(len(ed) > 0 for ed in mlp_neurons)

    flags = (
        (FLAG_ATTN_PROJ if has_ap else 0)
        | (FLAG_MLP_PROJ if has_mp else 0)
        | (FLAG_ATTN_ADD if has_aa else 0)
        | (FLAG_MLP_ADD if has_ma else 0)
        | (FLAG_MLP_NEURONS if has_ne else 0)
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    total_proj = 0
    total_add = 0
    total_neurons = 0

    with out_path.open("wb") as f:
        f.write(MGST_MAGIC)
        f.write(struct.pack("<IIII", 2, n_layers, width, flags))

        for l in range(n_layers):
            if has_ap:
                vecs, scs = orthogonalize_projections(*attn_proj[l]) if attn_proj is not None else ([], [])
                f.write(struct.pack("<I", len(vecs)))
                if vecs:
                    f.write(np.asarray(scs, dtype=np.float32).tobytes())
                    for v in vecs:
                        if v.shape != (width,):
                            raise ValueError(f"L{l} attn_proj shape {v.shape} != ({width},)")
                        f.write(v.astype(np.float32).tobytes())
                    total_proj += len(vecs)
            if has_mp:
                vecs, scs = orthogonalize_projections(*mlp_proj[l]) if mlp_proj is not None else ([], [])
                f.write(struct.pack("<I", len(vecs)))
                if vecs:
                    f.write(np.asarray(scs, dtype=np.float32).tobytes())
                    for v in vecs:
                        if v.shape != (width,):
                            raise ValueError(f"L{l} mlp_proj shape {v.shape} != ({width},)")
                        f.write(v.astype(np.float32).tobytes())
                    total_proj += len(vecs)
            if has_aa:
                vec, sc = attn_add[l] if attn_add is not None else (None, 0.0)
                if vec is None or abs(sc) < 1e-9:
                    f.write(struct.pack("<f", 0.0))
                else:
                    if vec.shape != (width,):
                        raise ValueError(f"L{l} attn_add shape {vec.shape} != ({width},)")
                    f.write(struct.pack("<f", float(sc)))
                    f.write(vec.astype(np.float32).tobytes())
                    total_add += 1
            if has_ma:
                vec, sc = mlp_add[l] if mlp_add is not None else (None, 0.0)
                if vec is None or abs(sc) < 1e-9:
                    f.write(struct.pack("<f", 0.0))
                else:
                    if vec.shape != (width,):
                        raise ValueError(f"L{l} mlp_add shape {vec.shape} != ({width},)")
                    f.write(struct.pack("<f", float(sc)))
                    f.write(vec.astype(np.float32).tobytes())
                    total_add += 1
            if has_ne:
                edits = mlp_neurons[l] if mlp_neurons is not None else []
                # Deduplicate by neuron_idx (last wins), sorted by idx
                dedup = sorted({int(idx): float(gain) for idx, gain in edits}.items())
                f.write(struct.pack("<I", len(dedup)))
                for idx, gain in dedup:
                    if idx < 0:
                        raise ValueError(f"Negative neuron index {idx} at layer {l}")
                    f.write(struct.pack("<If", idx, gain))
                total_neurons += len(dedup)

    return {
        "path": str(out_path),
        "version": 2,
        "flags": flags,
        "bytes": out_path.stat().st_size,
        "total_proj_vectors": total_proj,
        "total_add_sublayers": total_add,
        "total_neuron_edits": total_neurons,
    }


def write_mgst_v3(
    out_path: Path,
    *,
    n_layers: int,
    width: int,
    attn_proj: list[tuple[list[np.ndarray], list[float]]] | None = None,
    mlp_proj: list[tuple[list[np.ndarray], list[float]]] | None = None,
    attn_add: list[tuple[np.ndarray | None, float]] | None = None,
    mlp_add: list[tuple[np.ndarray | None, float]] | None = None,
    mlp_neurons: list[list[tuple[int, float]]] | None = None,
    head_gains: list[list[tuple[int, float]]] | None = None,
    attn_cond: list[dict[str, Any] | None] | None = None,
    mlp_cond: list[dict[str, Any] | None] | None = None,
    neuron_cond: list[dict[str, Any] | None] | None = None,
    attn_loreft: list[dict[str, Any] | None] | None = None,
    mlp_loreft: list[dict[str, Any] | None] | None = None,
) -> dict[str, Any]:
    """Write MGST v3 binary file (full superset of v2 + head gains + CAST phase/cond gating + rank-4 LoReFT)."""
    flags = 0
    if attn_proj is not None:
        flags |= FLAG_ATTN_PROJ
    if mlp_proj is not None:
        flags |= FLAG_MLP_PROJ
    if attn_add is not None:
        flags |= FLAG_ATTN_ADD
    if mlp_add is not None:
        flags |= FLAG_MLP_ADD
    if mlp_neurons is not None:
        flags |= FLAG_MLP_NEURONS
    if head_gains is not None:
        flags |= FLAG_HEAD_GAINS
    if attn_cond is not None:
        flags |= FLAG_ATTN_COND
    if mlp_cond is not None:
        flags |= FLAG_MLP_COND
    if neuron_cond is not None:
        flags |= FLAG_NEURON_COND
    if attn_loreft is not None:
        flags |= FLAG_ATTN_LOREFT
    if mlp_loreft is not None:
        flags |= FLAG_MLP_LOREFT

    out_path.parent.mkdir(parents=True, exist_ok=True)
    counts = {"proj": 0, "add": 0, "neurons": 0, "heads": 0, "cond": 0, "loreft": 0}

    def _unit(v: np.ndarray) -> np.ndarray:
        a = np.asarray(v, dtype=np.float64).reshape(-1)
        if a.shape[0] != width:
            raise ValueError(f"Vector width {a.shape[0]} != {width}")
        n = float(np.linalg.norm(a))
        return (a / n).astype("<f4") if n > 1e-8 else np.zeros(width, dtype="<f4")

    with out_path.open("wb") as f:
        f.write(MGST_MAGIC)
        f.write(struct.pack("<IIII", 3, n_layers, width, flags))
        for l in range(n_layers):
            if flags & FLAG_ATTN_PROJ:
                vecs, scs = orthogonalize_projections(*attn_proj[l]) if attn_proj and attn_proj[l] else ([], [])
                f.write(struct.pack("<I", len(vecs)))
                if vecs:
                    f.write(np.asarray(scs, dtype="<f4").tobytes())
                    for v in vecs:
                        f.write(np.asarray(v, dtype="<f4").tobytes())
                    counts["proj"] += len(vecs)
            if flags & FLAG_MLP_PROJ:
                vecs, scs = orthogonalize_projections(*mlp_proj[l]) if mlp_proj and mlp_proj[l] else ([], [])
                f.write(struct.pack("<I", len(vecs)))
                if vecs:
                    f.write(np.asarray(scs, dtype="<f4").tobytes())
                    for v in vecs:
                        f.write(np.asarray(v, dtype="<f4").tobytes())
                    counts["proj"] += len(vecs)
            if flags & FLAG_ATTN_ADD:
                v, sc = attn_add[l] if attn_add and attn_add[l] else (None, 0.0)
                if v is None or abs(float(sc)) < 1e-9:
                    f.write(struct.pack("<f", 0.0))
                else:
                    f.write(struct.pack("<f", float(sc)))
                    f.write(np.asarray(v, dtype="<f4").tobytes())
                    counts["add"] += 1
            if flags & FLAG_MLP_ADD:
                v, sc = mlp_add[l] if mlp_add and mlp_add[l] else (None, 0.0)
                if v is None or abs(float(sc)) < 1e-9:
                    f.write(struct.pack("<f", 0.0))
                else:
                    f.write(struct.pack("<f", float(sc)))
                    f.write(np.asarray(v, dtype="<f4").tobytes())
                    counts["add"] += 1
            if flags & FLAG_MLP_NEURONS:
                edits = mlp_neurons[l] if mlp_neurons and mlp_neurons[l] else []
                f.write(struct.pack("<I", len(edits)))
                for idx, g in edits:
                    f.write(struct.pack("<If", int(idx), float(g)))
                counts["neurons"] += len(edits)
            if flags & FLAG_HEAD_GAINS:
                hedits = head_gains[l] if head_gains and head_gains[l] else []
                f.write(struct.pack("<I", len(hedits)))
                for hi, hg in hedits:
                    f.write(struct.pack("<If", int(hi), float(hg)))
                counts["heads"] += len(hedits)
            for flag_bit, cond_arr in ((FLAG_ATTN_COND, attn_cond), (FLAG_MLP_COND, mlp_cond)):
                if flags & flag_bit:
                    c = cond_arr[l] if cond_arr and cond_arr[l] else None
                    pm = int(c.get("phase_mask", PHASE_ALL)) if c else PHASE_ALL
                    cm = int(c.get("cond_slot_mask", 0)) if c else 0
                    tau = float(c.get("tau", 0.0)) if c else 0.0
                    beta = float(c.get("beta", 0.0)) if (c and c.get("vec") is not None) else 0.0
                    f.write(struct.pack("<IIff", pm, cm, tau, beta))
                    if beta > 0.0:
                        f.write(_unit(c["vec"]).tobytes())
                        counts["cond"] += 1
            if flags & FLAG_NEURON_COND:
                c = neuron_cond[l] if neuron_cond and neuron_cond[l] else None
                pm = int(c.get("phase_mask", PHASE_ALL)) if c else PHASE_ALL
                tau = float(c.get("tau", 0.0)) if c else 0.0
                beta = float(c.get("beta", 0.0)) if (c and c.get("vec") is not None) else 0.0
                f.write(struct.pack("<Iff", pm, tau, beta))
                if beta > 0.0:
                    f.write(_unit(c["vec"]).tobytes())
                    counts["cond"] += 1
            for flag_bit, lr_arr in ((FLAG_ATTN_LOREFT, attn_loreft), (FLAG_MLP_LOREFT, mlp_loreft)):
                if flags & flag_bit:
                    lr = lr_arr[l] if lr_arr and lr_arr[l] else None
                    if not lr or int(lr.get("rank", 0)) <= 0 or abs(float(lr.get("scale", 0.0))) < 1e-9:
                        f.write(struct.pack("<If", 0, 0.0))
                    else:
                        rk = int(lr["rank"])
                        if rk > K_MAX_LOREFT_RANK:
                            raise ValueError(f"LoReFT rank {rk} > {K_MAX_LOREFT_RANK}")
                        sc = float(lr["scale"])
                        b = np.asarray(lr["b"], dtype="<f4").reshape(rk)
                        R = np.asarray(lr["R"], dtype="<f4").reshape(rk, width)
                        W = np.asarray(lr["W"], dtype="<f4").reshape(rk, width)
                        f.write(struct.pack("<If", rk, sc))
                        f.write(b.tobytes())
                        f.write(R.tobytes())
                        f.write(W.tobytes())
                        counts["loreft"] += 1
    return {
        "version": 3,
        "path": str(out_path),
        "n_layers": n_layers,
        "width": width,
        "flags": flags,
        "bytes": out_path.stat().st_size,
        **counts,
    }


def read_mgst_any(path: Path) -> dict[str, Any]:
    """Read MGST v1, v2, or v3 into a normalized dictionary."""
    with path.open("rb") as f:
        magic = f.read(4)
        if magic != MGST_MAGIC:
            raise ValueError(f"Bad MGST magic: {magic!r}")
        ver, n_layers, width, flags = struct.unpack("<IIII", f.read(16))
        if ver == 1:
            return read_mgst(path)
        if ver not in (2, 3):
            raise ValueError(f"Unsupported MGST version: {ver}")

        layers: list[dict[str, Any]] = []
        for _ in range(n_layers):
            entry: dict[str, Any] = {}
            if flags & FLAG_ATTN_PROJ:
                (k,) = struct.unpack("<I", f.read(4))
                scs = list(np.frombuffer(f.read(k * 4), dtype=np.float32)) if k else []
                vs = [np.frombuffer(f.read(width * 4), dtype=np.float32).copy() for _ in range(k)]
                entry["attn_proj"] = vs
                entry["attn_proj_scales"] = [float(s) for s in scs]
            if flags & FLAG_MLP_PROJ:
                (k,) = struct.unpack("<I", f.read(4))
                scs = list(np.frombuffer(f.read(k * 4), dtype=np.float32)) if k else []
                vs = [np.frombuffer(f.read(width * 4), dtype=np.float32).copy() for _ in range(k)]
                entry["mlp_proj"] = vs
                entry["mlp_proj_scales"] = [float(s) for s in scs]
            if flags & FLAG_ATTN_ADD:
                (sc,) = struct.unpack("<f", f.read(4))
                entry["attn_add_scale"] = float(sc)
                if sc != 0.0:
                    entry["attn_add"] = np.frombuffer(f.read(width * 4), dtype=np.float32).copy()
            if flags & FLAG_MLP_ADD:
                (sc,) = struct.unpack("<f", f.read(4))
                entry["mlp_add_scale"] = float(sc)
                if sc != 0.0:
                    entry["mlp_add"] = np.frombuffer(f.read(width * 4), dtype=np.float32).copy()
            if flags & FLAG_MLP_NEURONS:
                (cnt,) = struct.unpack("<I", f.read(4))
                edits = [struct.unpack("<If", f.read(8)) for _ in range(cnt)]
                entry["mlp_neurons"] = [(int(i), float(g)) for i, g in edits]
            if ver >= 3:
                if flags & FLAG_HEAD_GAINS:
                    (hcnt,) = struct.unpack("<I", f.read(4))
                    hedits = [struct.unpack("<If", f.read(8)) for _ in range(hcnt)]
                    entry["head_gains"] = [(int(i), float(g)) for i, g in hedits]
                for flag_bit, key in ((FLAG_ATTN_COND, "attn_cond"), (FLAG_MLP_COND, "mlp_cond")):
                    if flags & flag_bit:
                        pm, cm, tau, beta = struct.unpack("<IIff", f.read(16))
                        rec: dict[str, Any] = {"phase_mask": pm, "cond_slot_mask": cm, "tau": float(tau), "beta": float(beta)}
                        if beta > 0.0:
                            rec["vec"] = np.frombuffer(f.read(width * 4), dtype=np.float32).copy()
                        entry[key] = rec
                if flags & FLAG_NEURON_COND:
                    pm, tau, beta = struct.unpack("<Iff", f.read(12))
                    rec = {"phase_mask": pm, "tau": float(tau), "beta": float(beta)}
                    if beta > 0.0:
                        rec["vec"] = np.frombuffer(f.read(width * 4), dtype=np.float32).copy()
                    entry["neuron_cond"] = rec
                for flag_bit, key in ((FLAG_ATTN_LOREFT, "attn_loreft"), (FLAG_MLP_LOREFT, "mlp_loreft")):
                    if flags & flag_bit:
                        rk, sc = struct.unpack("<If", f.read(8))
                        if rk > 0:
                            b = np.frombuffer(f.read(rk * 4), dtype=np.float32).copy()
                            R = np.frombuffer(f.read(rk * width * 4), dtype=np.float32).reshape(rk, width).copy()
                            W = np.frombuffer(f.read(rk * width * 4), dtype=np.float32).reshape(rk, width).copy()
                            entry[key] = {"rank": int(rk), "scale": float(sc), "b": b, "R": R, "W": W}
                        else:
                            entry[key] = None
            layers.append(entry)
    return {"version": ver, "n_layers": n_layers, "width": width, "flags": flags, "layers": layers}


def extract_caa_directions(
    pos_acts: np.ndarray,
    neg_acts: np.ndarray,
    *,
    top_svd: bool = False,
) -> dict[str, Any]:
    """Extract per-layer contrastive steering directions (pos - neg) with SNR & stability metrics.

    Args:
        pos_acts: FP32 array [N_pos, n_layers, width]
        neg_acts: FP32 array [N_neg, n_layers, width]
        top_svd: If True and N_pos == N_neg, return the top-1 right singular vector of paired diffs
                 aligned with mean(pos - neg) instead of raw difference-in-means.
    """
    pos = np.asarray(pos_acts, dtype=np.float64)
    neg = np.asarray(neg_acts, dtype=np.float64)
    if pos.ndim != 3 or neg.ndim != 3 or pos.shape[1:] != neg.shape[1:]:
        raise ValueError(f"Expected [N, L, E] activation arrays with matching (L, E), got {pos.shape} vs {neg.shape}")
    n_pos, n_layers, width = pos.shape
    n_neg = neg.shape[0]
    if n_pos < 2 or n_neg < 2:
        raise ValueError("Need at least 2 positive and 2 negative examples to estimate stability/SNR")

    directions = np.zeros((n_layers, width), dtype=np.float32)
    raw_norms = np.zeros(n_layers, dtype=np.float32)
    snr = np.zeros(n_layers, dtype=np.float32)
    split_cos = np.zeros(n_layers, dtype=np.float32)

    for l in range(n_layers):
        mu_p = pos[:, l, :].mean(axis=0)
        mu_n = neg[:, l, :].mean(axis=0)
        diff = mu_p - mu_n
        dn = float(np.linalg.norm(diff))
        raw_norms[l] = dn
        if dn < 1e-9:
            continue

        if top_svd and n_pos == n_neg:
            paired = pos[:, l, :] - neg[:, l, :]
            _, _, vt = np.linalg.svd(paired, full_matrices=False)
            v = vt[0]
            if float(np.dot(v, diff)) < 0:
                v = -v
        else:
            v = diff / dn

        directions[l] = v.astype(np.float32)

        # Projection SNR: (mean_pos - mean_neg) / sqrt(0.5 * (var_pos + var_neg)) along v
        p_proj = pos[:, l, :] @ v
        n_proj = neg[:, l, :] @ v
        pooled_std = float(np.sqrt(0.5 * (p_proj.var(ddof=1) + n_proj.var(ddof=1)))) + 1e-12
        snr[l] = float((p_proj.mean() - n_proj.mean()) / pooled_std)

        # Even/odd split-half cosine stability
        d_even = pos[0::2, l, :].mean(axis=0) - neg[0::2, l, :].mean(axis=0)
        d_odd = pos[1::2, l, :].mean(axis=0) - neg[1::2, l, :].mean(axis=0)
        ne, no = float(np.linalg.norm(d_even)), float(np.linalg.norm(d_odd))
        split_cos[l] = float(np.dot(d_even, d_odd) / (ne * no + 1e-12)) if (ne > 1e-9 and no > 1e-9) else 0.0

    # Peak causal layers: high stability AND high SNR
    quality = snr * np.clip(split_cos, 0.0, 1.0)
    peak_layers = [int(i) for i in np.argsort(quality)[::-1][:10]]
    return {
        "directions": directions,
        "raw_norms": raw_norms,
        "snr": snr,
        "split_cos": split_cos,
        "peak_layers": peak_layers,
    }


def parse_neuron_spec(spec: str) -> tuple[int, int, float]:
    """Parse 'L38:14201=0.0' or '38:14201=0' -> (layer, neuron_idx, gain)."""
    left, eq, right = spec.partition("=")
    if not eq:
        raise ValueError(f"Expected L<layer>:<neuron>=<gain>, got {spec!r}")
    l_s, colon, n_s = left.partition(":")
    if not colon:
        raise ValueError(f"Expected L<layer>:<neuron>=<gain>, got {spec!r}")
    l_s = l_s.strip().lstrip("Ll")
    return int(l_s), int(n_s.strip()), float(right.strip())


def parse_layer_range(spec: str, n_layers: int) -> set[int]:
    """Parse '16-44' or 'all' or '12,18,24' into a set of valid layer indices."""
    s = spec.strip().lower()
    if s in ("", "all", "*"):
        return set(range(n_layers))
    out: set[int] = set()
    for part in s.split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-", 1)
            out.update(range(max(0, int(a)), min(n_layers, int(b) + 1)))
        else:
            idx = int(part)
            if 0 <= idx < n_layers:
                out.add(idx)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Compose MGST v2 multi-vector & surgical neuron rewiring files for Basalt")
    ap.add_argument("--out", required=True, type=Path, help="Output MGST v2 file path")
    ap.add_argument("--n-layers", type=int, default=52)
    ap.add_argument("--width", type=int, default=6656)
    ap.add_argument(
        "--base-mgst",
        action="append",
        default=[],
        help="Include an existing MGST v1/v2 file with optional scale: PATH[:SCALE] (repeatable)",
    )
    ap.add_argument(
        "--add-caa",
        action="append",
        default=[],
        help="Add CAA .npz file as additive boost or projection removal: PATH:add|proj:STRENGTH[:LAYERS]",
    )
    ap.add_argument(
        "--neuron",
        action="append",
        default=[],
        help="Surgical MLP neuron gain edit: L<layer>:<neuron>=<gain> (0.0=mute, 1.25=boost; repeatable)",
    )
    ap.add_argument(
        "--atlas-mute",
        action="append",
        default=[],
        help="Mute top-K neurons for a concept from a glimmer-scan atlas JSON: ATLAS.json:CONCEPT:TOP_K[:GAIN]",
    )
    args = ap.parse_args(argv)

    L, E = args.n_layers, args.width
    ap_vecs: list[list[np.ndarray]] = [[] for _ in range(L)]
    ap_scs: list[list[float]] = [[] for _ in range(L)]
    mp_vecs: list[list[np.ndarray]] = [[] for _ in range(L)]
    mp_scs: list[list[float]] = [[] for _ in range(L)]
    aa_vecs: list[np.ndarray | None] = [None for _ in range(L)]
    ma_vecs: list[np.ndarray | None] = [None for _ in range(L)]
    ne_list: list[list[tuple[int, float]]] = [[] for _ in range(L)]

    for item in args.base_mgst:
        p_s, sep, sc_s = item.rpartition(":")
        if sep and Path(p_s).exists():
            path, scale = Path(p_s), float(sc_s)
        else:
            path, scale = Path(item), 1.0
        m = read_mgst_any(path)
        if m["n_layers"] != L or m["width"] != E:
            raise ValueError(f"{path}: shape ({m['n_layers']},{m['width']}) != ({L},{E})")
        for l, ld in enumerate(m["layers"]):
            if m["version"] == 1:
                if "attn_proj" in ld and abs(ld["attn_s"] * scale) > 0:
                    ap_vecs[l].append(ld["attn_proj"])
                    ap_scs[l].append(ld["attn_s"] * scale)
                if "mlp_proj" in ld and abs(ld["mlp_s"] * scale) > 0:
                    mp_vecs[l].append(ld["mlp_proj"])
                    mp_scs[l].append(ld["mlp_s"] * scale)
                if "attn_add" in ld and abs(ld["attn_a"] * scale) > 0:
                    delta = ld["attn_add"] * np.float32(ld["attn_a"] * scale)
                    aa_vecs[l] = delta if aa_vecs[l] is None else (aa_vecs[l] + delta)
                if "mlp_add" in ld and abs(ld["mlp_a"] * scale) > 0:
                    delta = ld["mlp_add"] * np.float32(ld["mlp_a"] * scale)
                    ma_vecs[l] = delta if ma_vecs[l] is None else (ma_vecs[l] + delta)
            else:
                for v, s in zip(ld.get("attn_proj", []), ld.get("attn_proj_scales", [])):
                    if abs(s * scale) > 0:
                        ap_vecs[l].append(v)
                        ap_scs[l].append(s * scale)
                for v, s in zip(ld.get("mlp_proj", []), ld.get("mlp_proj_scales", [])):
                    if abs(s * scale) > 0:
                        mp_vecs[l].append(v)
                        mp_scs[l].append(s * scale)
                if "attn_add" in ld and abs(ld.get("attn_add_scale", 0.0) * scale) > 0:
                    delta = ld["attn_add"] * np.float32(ld["attn_add_scale"] * scale)
                    aa_vecs[l] = delta if aa_vecs[l] is None else (aa_vecs[l] + delta)
                if "mlp_add" in ld and abs(ld.get("mlp_add_scale", 0.0) * scale) > 0:
                    delta = ld["mlp_add"] * np.float32(ld["mlp_add_scale"] * scale)
                    ma_vecs[l] = delta if ma_vecs[l] is None else (ma_vecs[l] + delta)
                for n_idx, g in ld.get("mlp_neurons", []):
                    ne_list[l].append((n_idx, g))

    for spec in args.add_caa:
        parts = spec.split(":")
        if len(parts) < 3:
            raise ValueError(f"Expected PATH:add|proj:STRENGTH[:LAYERS], got {spec!r}")
        npz = np.load(Path(parts[0]))
        mode = parts[1].lower()
        strength = float(parts[2])
        layer_set = parse_layer_range(parts[3] if len(parts) > 3 else "all", L)
        dirs = npz["directions"].astype(np.float32)  # [L, E]
        for l in sorted(layer_set):
            v = dirs[l]
            if float(np.linalg.norm(v)) < 1e-6:
                continue
            if mode == "proj":
                ap_vecs[l].append(v)
                ap_scs[l].append(strength)
                mp_vecs[l].append(v)
                mp_scs[l].append(strength)
            elif mode == "add":
                delta = v * np.float32(strength)
                ma_vecs[l] = delta if ma_vecs[l] is None else (ma_vecs[l] + delta)
            else:
                raise ValueError(f"Unknown CAA mode {mode!r}; expected 'add' or 'proj'")

    for spec in args.neuron:
        l, n_idx, gain = parse_neuron_spec(spec)
        if not (0 <= l < L):
            raise ValueError(f"Layer {l} out of range 0..{L - 1}")
        ne_list[l].append((n_idx, gain))

    for spec in args.atlas_mute:
        parts = spec.split(":")
        if len(parts) < 3:
            raise ValueError(f"Expected ATLAS.json:CONCEPT:TOP_K[:GAIN], got {spec!r}")
        atlas = json.loads(Path(parts[0]).read_text(encoding="utf-8"))
        concept = parts[1]
        top_k = int(parts[2])
        gain = float(parts[3]) if len(parts) > 3 else 0.0
        items = atlas.get("concept_neurons", {}).get(concept, [])
        if not items:
            raise ValueError(f"Concept {concept!r} not found in {parts[0]}")
        for it in items[:top_k]:
            ne_list[int(it["layer"])].append((int(it["neuron"]), gain))

    summary = write_mgst_v2(
        args.out,
        n_layers=L,
        width=E,
        attn_proj=list(zip(ap_vecs, ap_scs)),
        mlp_proj=list(zip(mp_vecs, mp_scs)),
        attn_add=[(v, 1.0 if v is not None else 0.0) for v in aa_vecs],
        mlp_add=[(v, 1.0 if v is not None else 0.0) for v in ma_vecs],
        mlp_neurons=ne_list,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
