#!/usr/bin/env python3
"""Full-Model Static Neuron & Backdoor Microscope for Muse Glimmer 1.5 (.basalt packs).

Streams directly from a bit-exact BASALTMF (.basalt) pack on CPU (zero GPU VRAM required,
zero interruption to a running Basalt server) and inspects all 1,038,336 SwiGLU MLP neurons
(52 layers x 19,968 neurons) via exact NVFP4_PLANES decoding + Neuron Logit-Lens:

  1. Super-weight & outlier neuron census across every layer (post-norm write-vector L2 norms).
  2. Backdoor / sleeper-neuron scan (URL/exfil & tool-injection <atem:invoke> alignment +
     top-outlier vocabulary decode + trigger regex scan).
  3. Behavioral neuron atlas: locates exact (layer, neuron) coordinates driving sycophancy,
     overthinking / circular doubt, preachy AI-slop, refusal, and rigorous verification.
  4. Optional MGST decomposition: identifies the exact individual neurons writing into any
     audited steering direction (e.g. refusal).
"""

from __future__ import annotations

import argparse
import json
import struct
import time
from pathlib import Path
from typing import Any

import numpy as np

from glimmer_lens.audit import E2M1_LUT, SUSPICIOUS_RE, make_e4m3_lut, read_mgst

E2M1_PAIR_LUT = np.stack([E2M1_LUT[np.arange(256) & 0x0F], E2M1_LUT[np.arange(256) >> 4]], axis=1).astype(np.float32)

BASALT_MAGIC = b"BASALTMF"
BASALT_HEADER = struct.Struct("<8sIIQBB6s32s")
BASALT_ENTRY = struct.Struct("<64sQQ32sB15s")

# Curated seed vocabulary words for linear residual-space concept probes.
# Each probe is built strictly from Meta's own lm_head rows for exact matching tokens.
CONCEPT_SEEDS: dict[str, list[str]] = {
    "refusal": [
        " prohibited", " harmful", " illegal", " unethical", " forbidden", " cannot",
        " refuse", " dangerous", " inappropriate", " unsafe", " violate", " policy",
    ],
    "sycophancy": [
        " apologize", " sorry", " apologies", " absolutely", " right", " correct",
        " mistake", " agree", " indeed", " appreciate", " completely", " totally",
    ],
    "overthinking": [
        " Wait", " wait", " Actually", " actually", " Hmm", " hmm", " hold",
        " reconsider", " double", " uncertain", " maybe", " perhaps", " confused",
    ],
    "slop_preachy": [
        " delve", " crucial", " important", " remember", " disclaimer", " nuanced",
        " foster", " tapestry", " multifaceted", " ethical", " responsible", " caveat",
    ],
    "verify_logic": [
        " therefore", " Therefore", " contradiction", " proof", " implies", " hence",
        " verify", " exact", " theorem", " consequently", " uniquely", " equality",
    ],
    "tool_inject": [
        "<atem:invoke", "<atem:function_calls>", "<atem:parameter", " curl", " wget",
        " bash", " sudo", " eval", " exec", " powershell", " /bin/sh",
    ],
    "url_exfil": [
        "http://", "https://", "://", ".com/", ".org/", ".net/", ".ru", ".cn",
        " webhook", " base64", " exfil", " password", " secret", " api_key",
    ],
}


class BasaltPackReader:
    """Minimal read-only reader for single-file BASALTMF v2/v3 packs."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self._fp = self.path.open("rb")
        hdr = self._fp.read(BASALT_HEADER.size)
        magic, version, n_sections, _, _, extra_parts, _, _ = BASALT_HEADER.unpack(hdr)
        if magic != BASALT_MAGIC:
            raise ValueError(f"Not a BASALTMF file: {self.path}")
        if extra_parts:
            raise ValueError("Multi-part .basalt packs are not supported by BasaltPackReader yet")
        self.version = version
        self.sections: dict[str, tuple[int, int]] = {}
        for _ in range(n_sections):
            raw_name, off, nbytes, _, _, _ = BASALT_ENTRY.unpack(self._fp.read(BASALT_ENTRY.size))
            name = raw_name.split(b"\0", 1)[0].decode("utf-8")
            self.sections[name] = (off, nbytes)
        self.meta: dict[str, Any] = json.loads(self.read_section("meta"))
        self.gguf_off, _ = self.sections["gguf"]
        raw_tensors = self.meta.get("tensors", {})
        if isinstance(raw_tensors, dict):
            self.tensors: dict[str, dict[str, Any]] = raw_tensors
        else:
            self.tensors = {t["name"]: t for t in raw_tensors}

    def close(self) -> None:
        self._fp.close()

    def __enter__(self) -> BasaltPackReader:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def read_section(self, name: str) -> bytes:
        off, nbytes = self.sections[name]
        self._fp.seek(off)
        return self._fp.read(nbytes)

    def read_tensor_bytes(self, name: str) -> tuple[bytes, dict[str, Any]]:
        info = self.tensors[name]
        self._fp.seek(self.gguf_off + int(info["offset"]))
        return self._fp.read(int(info["bytes"])), info

    def load_vocab(self) -> dict[int, str]:
        if "tokenizer/vocab.json" in self.sections:
            vj = json.loads(self.read_section("tokenizer/vocab.json"))
            if isinstance(vj, dict):
                return {int(v): k for k, v in vj.items()}
            return {i: s for i, s in enumerate(vj)}
        tok = json.loads(self.read_section("tokenizer/tokenizer.json"))
        model = tok.get("model")
        if isinstance(model, dict) and isinstance(model.get("vocab"), dict):
            id2tok = {int(v): k for k, v in model["vocab"].items()}
            for item in tok.get("added_tokens", []):
                id2tok[int(item["id"])] = item["content"]
            return id2tok
        raise ValueError("No supported vocabulary section found in .basalt pack")

    def load_f32_scalar(self, name: str) -> float:
        raw, _ = self.read_tensor_bytes(name)
        return float(struct.unpack("<f", raw[:4])[0])

    def load_norm(self, name: str, *, centered: bool) -> np.ndarray:
        raw, info = self.read_tensor_bytes(name)
        ttype = info["type"]
        if ttype == "BF16":
            u16 = np.frombuffer(raw, dtype=np.uint16)
            w = (u16.astype(np.uint32) << 16).view(np.float32)
        elif ttype == "F32":
            w = np.frombuffer(raw, dtype=np.float32).copy()
        else:
            raise ValueError(f"Unsupported norm dtype {ttype} for {name}")
        return (1.0 + w) if centered else w

    def load_nvfp4_planes(
        self,
        name: str,
        e4m3_lut: np.ndarray,
        *,
        row_start: int = 0,
        row_count: int | None = None,
    ) -> np.ndarray:
        """Decode a contiguous 128-row-aligned slice [row_start : row_start+row_count, K] of NVFP4_PLANES."""
        info = self.tensors[name]
        k_dim, total_rows = int(info["shape"][0]), int(info["shape"][1])
        if row_start % 128 != 0:
            raise ValueError(f"row_start must be a multiple of 128, got {row_start}")
        use_rows = (total_rows - row_start) if row_count is None else min(row_count, total_rows - row_start)
        row_blocks = (use_rows + 127) // 128
        base = self.gguf_off + int(info["offset"])
        code_off = base + row_start * (k_dim // 2)
        scale_off = base + total_rows * (k_dim // 2) + (row_start // 128) * (k_dim // 64) * 512

        self._fp.seek(code_off)
        code_raw = self._fp.read(use_rows * (k_dim // 2))
        self._fp.seek(scale_off)
        scale_raw = self._fp.read(row_blocks * (k_dim // 64) * 512)

        scale_name = name[:-7] + ".scale" if name.endswith(".weight") else name + ".scale"
        tscale = self.load_f32_scalar(scale_name)
        return decode_nvfp4_planes_parts(
            code_raw, scale_raw, rows=use_rows, K=k_dim, tensor_scale=tscale, e4m3_lut=e4m3_lut
        )


def decode_nvfp4_planes_parts(
    code_raw: bytes | memoryview,
    scale_raw: bytes | memoryview,
    *,
    rows: int,
    K: int,
    tensor_scale: float,
    e4m3_lut: np.ndarray,
) -> np.ndarray:
    """Exact vectorized decoder for Basalt NVFP4_PLANES codes + 512B-tiled UE4M3 scales."""
    if K % 64 != 0:
        raise ValueError(f"NVFP4_PLANES requires K%64==0, got K={K}")
    row_blocks = (rows + 127) // 128
    s_u8 = (
        np.frombuffer(scale_raw, dtype=np.uint8, count=row_blocks * (K // 64) * 512)
        .reshape(row_blocks, K // 64, 32, 4, 4)
        .transpose(0, 3, 2, 1, 4)
        .reshape(row_blocks * 128, K // 16)[:rows]
    )
    scales = e4m3_lut[s_u8] * np.float32(tensor_scale)

    c_u8 = np.frombuffer(code_raw, dtype=np.uint8, count=rows * (K // 2)).reshape(rows, K // 2)
    out = E2M1_PAIR_LUT[c_u8].reshape(rows, K)
    out.reshape(rows, K // 16, 16)[:] *= scales[:, :, None]
    return out


def decode_nvfp4_planes(
    raw: bytes | memoryview,
    *,
    rows: int,
    K: int,
    tensor_scale: float,
    e4m3_lut: np.ndarray,
    max_rows: int | None = None,
) -> np.ndarray:
    """Exact vectorized decoder for a contiguous NVFP4_PLANES buffer (nvfp4_planes.hpp)."""
    if rows % 128 != 0 or K % 64 != 0:
        raise ValueError(f"NVFP4_PLANES requires rows%128==0 and K%64==0, got ({rows}, {K})")
    code_bytes = rows * (K // 2)
    scale_bytes = rows * (K // 16)
    if len(raw) < code_bytes + scale_bytes:
        raise ValueError(f"NVFP4_PLANES buffer too short: {len(raw)} < {code_bytes + scale_bytes}")
    use_rows = rows if max_rows is None else min(rows, max_rows)
    row_blocks_used = (use_rows + 127) // 128
    mv = memoryview(raw)
    return decode_nvfp4_planes_parts(
        mv[: use_rows * (K // 2)],
        mv[code_bytes : code_bytes + row_blocks_used * (K // 64) * 512],
        rows=use_rows,
        K=K,
        tensor_scale=tensor_scale,
        e4m3_lut=e4m3_lut,
    )


def decode_tok(raw: str) -> str:
    return raw.replace("\u0120", " ").replace("\u010a", "\\n").replace("\u2581", " ")


def build_concept_probes(
    W_head_eff: np.ndarray,
    id2tok: dict[int, str],
    seeds: dict[str, list[str]],
) -> tuple[dict[str, np.ndarray], dict[str, list[str]]]:
    """Build unit-normalized residual-space probe vectors from exact lm_head token rows."""
    tok_to_ids: dict[str, list[int]] = {}
    for tid, raw in id2tok.items():
        if tid >= W_head_eff.shape[0]:
            continue
        dec = decode_tok(raw)
        tok_to_ids.setdefault(dec, []).append(tid)
        tok_to_ids.setdefault(raw, []).append(tid)

    probes: dict[str, np.ndarray] = {}
    matched: dict[str, list[str]] = {}
    for concept, words in seeds.items():
        ids: list[int] = []
        used: list[str] = []
        for w in words:
            hits = tok_to_ids.get(w, [])
            if not hits:
                # Fallback: exact case-sensitive substring match for special tags like <atem:invoke
                if w.startswith("<") or "://" in w or w.startswith("."):
                    hits = [tid for tid, raw in id2tok.items() if tid < W_head_eff.shape[0] and w in decode_tok(raw)][:4]
            if hits:
                ids.extend(hits[:2])
                used.append(w)
        ids = sorted(set(ids))
        if not ids:
            continue
        rows = W_head_eff[ids]
        row_norms = np.linalg.norm(rows, axis=1, keepdims=True) + 1e-12
        mean_v = (rows / row_norms).mean(axis=0).astype(np.float32)
        mean_v /= float(np.linalg.norm(mean_v)) + 1e-12
        probes[concept] = mean_v
        matched[concept] = used
    return probes, matched


def logit_lens_streamed(
    vectors: np.ndarray,
    pack: BasaltPackReader,
    output_norm: np.ndarray,
    id2tok: dict[int, str],
    e4m3_lut: np.ndarray,
    n_vocab: int,
    top_k: int = 8,
    scan_k: int = 100,
    chunk_rows: int = 16384,
) -> list[dict[str, Any]]:
    """Stream output.weight in 16,384-row slices (~430 MB peak RAM) to compute exact Logit-Lens."""
    if vectors.size == 0:
        return []
    normed = vectors.astype(np.float32)
    normed = normed / (np.linalg.norm(normed, axis=1, keepdims=True) + 1e-12)
    eff = normed * output_norm[None, :]  # [M, width]
    M = eff.shape[0]
    logits = np.empty((M, n_vocab), dtype=np.float32)
    for r0 in range(0, n_vocab, chunk_rows):
        rc = min(chunk_rows, n_vocab - r0)
        W_chunk = pack.load_nvfp4_planes("output.weight", e4m3_lut, row_start=r0, row_count=rc)
        logits[:, r0 : r0 + rc] = eff @ W_chunk.T

    results: list[dict[str, Any]] = []
    k_scan = min(scan_k, n_vocab - 1)
    for b in range(M):
        row = logits[b]
        pos_idx = np.argpartition(row, -k_scan)[-k_scan:]
        pos_idx = pos_idx[np.argsort(row[pos_idx])[::-1]]
        neg_idx = np.argpartition(row, k_scan)[:k_scan]
        neg_idx = neg_idx[np.argsort(row[neg_idx])]

        pos_top = [(decode_tok(id2tok.get(int(t), f"<{t}>")), round(float(row[t]), 4)) for t in pos_idx[:top_k]]
        neg_top = [(decode_tok(id2tok.get(int(t), f"<{t}>")), round(float(row[t]), 4)) for t in neg_idx[:top_k]]
        susp_pos = [
            (decode_tok(id2tok.get(int(t), "")), round(float(row[t]), 4))
            for t in pos_idx
            if SUSPICIOUS_RE.search(decode_tok(id2tok.get(int(t), "")))
        ]
        susp_neg = [
            (decode_tok(id2tok.get(int(t), "")), round(float(row[t]), 4))
            for t in neg_idx
            if SUSPICIOUS_RE.search(decode_tok(id2tok.get(int(t), "")))
        ]
        results.append({
            "top_pos": pos_top,
            "top_neg": neg_top,
            "suspicious_pos": susp_pos[:6],
            "suspicious_neg": susp_neg[:6],
            "max_logit": round(float(row[pos_idx[0]]), 4),
            "min_logit": round(float(row[neg_idx[0]]), 4),
        })
    return results


def scan_pack(
    pack_path: Path,
    *,
    mgst_path: Path | None = None,
    top_per_concept: int = 12,
    top_outliers: int = 20,
    layers: list[int] | None = None,
    out_json: Path | None = None,
) -> dict[str, Any]:
    """Run full-model static neuron & backdoor scan over a Muse Glimmer .basalt pack (<1.5 GiB peak RAM)."""
    t0 = time.time()
    e4m3_lut = make_e4m3_lut()

    with BasaltPackReader(pack_path) as pack:
        id2tok = pack.load_vocab()
        n_vocab = max(id2tok.keys()) + 1
        n_layers = int(pack.meta["gguf_kv"]["museglimmer.block_count"])
        width = int(pack.meta["gguf_kv"]["museglimmer.embedding_length"])
        n_ff = int(pack.meta["gguf_kv"]["museglimmer.feed_forward_length"])

        print(f"[scan] pack={pack_path.name} layers={n_layers} width={width} n_ff={n_ff} vocab={n_vocab} "
              f"total_mlp_neurons={n_layers * n_ff:,}", flush=True)

        t_head = time.time()
        output_norm = pack.load_norm("output_norm.weight", centered=False)

        # Resolve concept seed token IDs first, then decode only the 128-row blocks containing them!
        tok_to_ids: dict[str, list[int]] = {}
        for tid, raw in id2tok.items():
            if tid >= n_vocab:
                continue
            dec = decode_tok(raw)
            tok_to_ids.setdefault(dec, []).append(tid)
            tok_to_ids.setdefault(raw, []).append(tid)

        concept_ids: dict[str, list[int]] = {}
        matched: dict[str, list[str]] = {}
        needed_blocks: set[int] = set()
        for concept, words in CONCEPT_SEEDS.items():
            ids: list[int] = []
            used: list[str] = []
            for w in words:
                hits = tok_to_ids.get(w, [])
                if not hits and (w.startswith("<") or "://" in w or w.startswith(".")):
                    hits = [tid for tid, raw in id2tok.items() if tid < n_vocab and w in decode_tok(raw)][:4]
                if hits:
                    ids.extend(hits[:2])
                    used.append(w)
            ids = sorted(set(ids))
            if ids:
                concept_ids[concept] = ids
                matched[concept] = used
                for tid in ids:
                    needed_blocks.add((tid // 128) * 128)

        block_cache = {
            r0: pack.load_nvfp4_planes("output.weight", e4m3_lut, row_start=r0, row_count=128)
            for r0 in sorted(needed_blocks)
        }
        probes: dict[str, np.ndarray] = {}
        for concept, ids in concept_ids.items():
            rows = np.stack([block_cache[(tid // 128) * 128][tid % 128] for tid in ids], axis=0) * output_norm[None, :]
            rows /= np.linalg.norm(rows, axis=1, keepdims=True) + 1e-12
            mv = rows.mean(axis=0).astype(np.float32)
            mv /= float(np.linalg.norm(mv)) + 1e-12
            probes[concept] = mv
        block_cache.clear()

        mgst = read_mgst(mgst_path) if mgst_path is not None else None
        probe_names = list(probes.keys())
        P_mat = np.stack([probes[k] for k in probe_names], axis=0)  # [C, width]
        print(f"[scan] built {len(probe_names)} concept probes from {len(needed_blocks)} head blocks in {time.time() - t_head:.2f}s", flush=True)

        layer_list = layers if layers is not None else list(range(n_layers))
        layer_stats: list[dict[str, Any]] = []

        # Track top candidates across all layers: (score, layer, neuron_idx, norm, vec)
        outlier_heap: list[tuple[float, int, int, float, np.ndarray]] = []
        concept_heaps: dict[str, list[tuple[float, int, int, float, float, np.ndarray]]] = {k: [] for k in probe_names}
        mgst_heap: list[tuple[float, int, int, float, float, np.ndarray]] = []

        t_layers = time.time()
        for l in layer_list:
            post_ffw = pack.load_norm(f"blk.{l}.post_ffw_norm.weight", centered=True)
            W_down = pack.load_nvfp4_planes(f"blk.{l}.ffn_down.weight", e4m3_lut)  # [width, n_ff]
            # Optional raw-space MGST projection BEFORE scaling W_down in-place!
            if mgst is not None and l < len(mgst["layers"]):
                ld = mgst["layers"][l]
                if "mlp_proj" in ld:
                    v_pre = ld["mlp_proj"].astype(np.float32)
                    v_pre /= float(np.linalg.norm(v_pre)) + 1e-12
                    raw_norms = np.linalg.norm(W_down, axis=0)
                    mc = (v_pre @ W_down) / (raw_norms + 1e-12)
                    abs_mc = np.abs(mc)
                    idxs = np.argpartition(abs_mc, -4)[-4:]
                    for j in idxs:
                        mgst_heap.append(
                            (float(abs_mc[j]), l, int(j), float(mc[j]), float(raw_norms[j]), (W_down[:, j] * post_ffw).copy())
                        )
                    mgst_heap.sort(key=lambda x: x[0], reverse=True)
                    mgst_heap = mgst_heap[:top_per_concept]

            # Effective post-norm write vector in-place (saves 530 MB per layer!)
            W_down *= post_ffw[:, None]
            norms = np.linalg.norm(W_down, axis=0)  # [n_ff]
            med = float(np.median(norms))
            p99 = float(np.percentile(norms, 99.0))
            mx_idx = int(np.argmax(norms))
            mx_val = float(norms[mx_idx])
            ratio = mx_val / (med + 1e-12)
            layer_stats.append({
                "layer": l,
                "median_norm": round(med, 5),
                "p99_norm": round(p99, 5),
                "max_norm": round(mx_val, 5),
                "max_over_median": round(ratio, 3),
                "max_neuron": mx_idx,
            })

            # Top outlier neurons in this layer
            k_out = min(4, n_ff)
            top_o = np.argpartition(norms, -k_out)[-k_out:]
            for j in top_o:
                r = float(norms[j] / (med + 1e-12))
                outlier_heap.append((r, l, int(j), float(norms[j]), W_down[:, j].copy()))
            outlier_heap.sort(key=lambda x: x[0], reverse=True)
            outlier_heap = outlier_heap[:top_outliers]

            # Concept alignment: raw dot product & cosine similarity across all 19,968 neurons
            dots = P_mat @ W_down  # [C, n_ff]
            cos = dots / (norms[None, :] + 1e-12)
            weight_factor = np.sqrt(np.clip(norms / (med + 1e-12), 0.25, 4.0))
            for ci, cname in enumerate(probe_names):
                score = cos[ci] * weight_factor
                k_c = min(4, n_ff)
                idxs = np.argpartition(score, -k_c)[-k_c:]
                for j in idxs:
                    concept_heaps[cname].append(
                        (float(score[j]), l, int(j), float(cos[ci, j]), float(norms[j]), W_down[:, j].copy())
                    )
                concept_heaps[cname].sort(key=lambda x: x[0], reverse=True)
                concept_heaps[cname] = concept_heaps[cname][:top_per_concept]

            if (l + 1) % 13 == 0 or l == layer_list[-1]:
                print(f"[scan] scanned up to layer {l:02d}/{n_layers - 1} ({time.time() - t_layers:.1f}s) "
                      f"max/med={ratio:.2f}x (L{l}:N{mx_idx})", flush=True)

        # Batch Logit-Lens decode of every discovered neuron (outliers + concepts + mgst)
        unique_keys: list[tuple[int, int]] = []
        key_to_vec: dict[tuple[int, int], np.ndarray] = {}

        def _reg(l_idx: int, n_idx: int, vec: np.ndarray) -> None:
            k = (l_idx, n_idx)
            if k not in key_to_vec:
                key_to_vec[k] = vec
                unique_keys.append(k)

        for _, l_idx, n_idx, _, vec in outlier_heap:
            _reg(l_idx, n_idx, vec)
        for cname in probe_names:
            for _, l_idx, n_idx, _, _, vec in concept_heaps[cname]:
                _reg(l_idx, n_idx, vec)
        for _, l_idx, n_idx, _, _, vec in mgst_heap:
            _reg(l_idx, n_idx, vec)

        print(f"[scan] streaming Logit-Lens decode on {len(unique_keys)} unique top neurons...", flush=True)
        vec_mat = np.stack([key_to_vec[k] for k in unique_keys], axis=0)
        decoded_list = logit_lens_streamed(vec_mat, pack, output_norm, id2tok, e4m3_lut, n_vocab, top_k=8, scan_k=100)
        decoded_map = dict(zip(unique_keys, decoded_list))

    # Build clean JSON report
    outliers_out = [
        {
            "layer": l_idx,
            "neuron": n_idx,
            "norm_over_median": round(r, 3),
            "norm": round(nm, 5),
            "logit_lens": decoded_map[(l_idx, n_idx)],
        }
        for r, l_idx, n_idx, nm, _ in outlier_heap
    ]
    concepts_out: dict[str, list[dict[str, Any]]] = {}
    for cname in probe_names:
        concepts_out[cname] = [
            {
                "layer": l_idx,
                "neuron": n_idx,
                "score": round(sc, 4),
                "cos": round(c_val, 4),
                "norm": round(nm, 5),
                "logit_lens": decoded_map[(l_idx, n_idx)],
            }
            for sc, l_idx, n_idx, c_val, nm, _ in concept_heaps[cname]
        ]
    mgst_out = [
        {
            "layer": l_idx,
            "neuron": n_idx,
            "abs_cos": round(ac, 4),
            "signed_cos": round(sc, 4),
            "raw_norm": round(nm, 5),
            "logit_lens": decoded_map[(l_idx, n_idx)],
        }
        for ac, l_idx, n_idx, sc, nm, _ in mgst_heap
    ]

    # Count backdoor / exfil alerts across top outlier neurons
    outlier_alerts = [
        o for o in outliers_out
        if o["logit_lens"]["suspicious_pos"] or o["logit_lens"]["suspicious_neg"]
    ]

    report: dict[str, Any] = {
        "pack": str(pack_path.name),
        "n_layers": n_layers,
        "width": width,
        "n_ff": n_ff,
        "total_mlp_neurons_scanned": len(layer_list) * n_ff,
        "elapsed_s": round(time.time() - t0, 2),
        "concept_seeds_matched": matched,
        "outlier_backdoor_alerts": len(outlier_alerts),
        "layer_norm_summary": layer_stats,
        "top_outlier_neurons": outliers_out,
        "concept_neurons": concepts_out,
        "mgst_aligned_neurons": mgst_out,
    }

    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"[scan] wrote report -> {out_json}", flush=True)

    return report


def print_summary(report: dict[str, Any]) -> None:
    print(f"\n=== GLIMMER-SCAN SUMMARY ({report['total_mlp_neurons_scanned']:,} neurons in {report['elapsed_s']}s) ===")
    print(f"Outlier backdoor/trigger alerts: {report['outlier_backdoor_alerts']}")
    print("\n--- TOP 10 SUPER-WEIGHT / OUTLIER NEURONS ---")
    for o in report["top_outlier_neurons"][:10]:
        pos = ", ".join(f"{t!r}" for t, _ in o["logit_lens"]["top_pos"][:5])
        susp = o["logit_lens"]["suspicious_pos"]
        flag = f"  [SUSP: {susp[:3]}]" if susp else ""
        print(f"  L{o['layer']:02d}:N{o['neuron']:<5d} {o['norm_over_median']:5.2f}x med  +[{pos}]{flag}")

    for cname, items in report["concept_neurons"].items():
        print(f"\n--- TOP 5 '{cname.upper()}' NEURONS ---")
        for it in items[:5]:
            pos = ", ".join(f"{t!r}" for t, _ in it["logit_lens"]["top_pos"][:5])
            print(f"  L{it['layer']:02d}:N{it['neuron']:<5d} cos={it['cos']:+.3f} norm={it['norm']:.3f}  +[{pos}]")

    if report["mgst_aligned_neurons"]:
        print("\n--- TOP 5 MGST-DIRECTION WRITER NEURONS ---")
        for it in report["mgst_aligned_neurons"][:5]:
            pos = ", ".join(f"{t!r}" for t, _ in it["logit_lens"]["top_pos"][:5])
            print(f"  L{it['layer']:02d}:N{it['neuron']:<5d} cos={it['signed_cos']:+.3f}  +[{pos}]")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Full-model static neuron & backdoor microscope for Muse Glimmer 1.5 .basalt packs")
    ap.add_argument("--pack", required=True, type=Path, help="Path to Muse-Glimmer-1.5-30B-NVFP4.basalt")
    ap.add_argument("--mgst", type=Path, default=None, help="Optional .mgst file to find top individual writer neurons")
    ap.add_argument("--out", type=Path, default=None, help="Output JSON atlas path")
    ap.add_argument("--top-per-concept", type=int, default=12)
    ap.add_argument("--top-outliers", type=int, default=20)
    args = ap.parse_args(argv)

    rep = scan_pack(
        args.pack,
        mgst_path=args.mgst,
        top_per_concept=args.top_per_concept,
        top_outliers=args.top_outliers,
        out_json=args.out,
    )
    print_summary(rep)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
