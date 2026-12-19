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

FLAG_ATTN_PROJ = 1 << 0
FLAG_MLP_PROJ = 1 << 1
FLAG_ATTN_ADD = 1 << 2
FLAG_MLP_ADD = 1 << 3
FLAG_MLP_NEURONS = 1 << 4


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


def read_mgst_any(path: Path) -> dict[str, Any]:
    """Read either MGST v1 or MGST v2 into a normalized dictionary."""
    with path.open("rb") as f:
        magic = f.read(4)
        if magic != MGST_MAGIC:
            raise ValueError(f"Bad MGST magic: {magic!r}")
        ver, n_layers, width, flags = struct.unpack("<IIII", f.read(16))
        if ver == 1:
            return read_mgst(path)
        if ver != 2:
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
            layers.append(entry)
    return {"version": 2, "n_layers": n_layers, "width": width, "flags": flags, "layers": layers}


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
