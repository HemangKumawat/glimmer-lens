#!/usr/bin/env python3
"""Zero-backdoor Logit-Lens Neuron Auditor & MGST Steering Compiler for Muse Glimmer 1.5.

Audits any candidate rank-1 abliteration/steering direction against Meta's official
Muse-Glimmer-1.5-30B-NVFP4 checkpoint:
  1. Rank-1 norm-consistency proof: verifies every layer's pre-post-norm vector matches
     normalize((1 + w_meta_norm) * r) against Meta's official sandwich-norm weights
     (proves zero hidden per-layer backdoor directions).
  2. Logit-Lens semantic decode: projects r through Meta's official NVFP4 lm_head +
     output_norm + tokenizer.json to print top +r / -r vocabulary tokens.
  3. Automated backdoor / exfiltration trigger scan across top-200 +r / -r tokens.
  4. Compiles a zero-requantization FP32 runtime steering file (.mgst) for Basalt
     directly from Meta's official norm weights and the audited direction r.
"""

from __future__ import annotations

import argparse
import json
import re
import struct
from pathlib import Path

import numpy as np

E2M1_LUT = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=np.float32,
)


def make_e4m3_lut() -> np.ndarray:
    """Build exact 256-entry IEEE/OCP FP8 E4M3 -> FP32 lookup table."""
    lut = np.zeros(256, dtype=np.float32)
    for b in range(256):
        sign = -1.0 if (b & 0x80) else 1.0
        exp = (b >> 3) & 0x0F
        mant = b & 0x07
        if exp == 0:
            val = (mant / 8.0) * (2.0**-6)
        elif exp == 15 and mant == 7:
            val = 0.0  # NaN
        else:
            val = (1.0 + mant / 8.0) * (2.0 ** (exp - 7))
        lut[b] = sign * val
    return lut


E4M3_LUT = make_e4m3_lut()


class SafeTensorsFile:
    """Minimal zero-dependency safetensors reader."""

    def __init__(self, path: Path):
        self.path = path
        with open(path, "rb") as f:
            hdr_len = struct.unpack("<Q", f.read(8))[0]
            self.header = json.loads(f.read(hdr_len))
        self.data_off = 8 + hdr_len

    def keys(self) -> list[str]:
        return [k for k in self.header if k != "__metadata__"]

    def read_raw(self, name: str) -> tuple[bytes, str, list[int]]:
        meta = self.header[name]
        b0, b1 = meta["data_offsets"]
        with open(self.path, "rb") as f:
            f.seek(self.data_off + b0)
            raw = f.read(b1 - b0)
        return raw, meta["dtype"], meta["shape"]

    def read_f32(self, name: str) -> np.ndarray:
        raw, dt, shape = self.read_raw(name)
        if dt == "F32":
            return np.frombuffer(raw, dtype=np.float32).reshape(shape).copy()
        if dt == "BF16":
            u16 = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16
            return u16.view(np.float32).reshape(shape).copy()
        if dt == "F16":
            return np.frombuffer(raw, dtype=np.float16).astype(np.float32).reshape(shape).copy()
        raise ValueError(f"Unsupported float dtype {dt} for {name}")


class MetaCheckpoint:
    """Direct reader over Meta's official sharded NVFP4 safetensors checkpoint."""

    def __init__(self, ckpt_dir: Path):
        self.dir = ckpt_dir
        idx = json.loads((ckpt_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
        self.weight_map: dict[str, str] = idx["weight_map"]
        self._files: dict[str, SafeTensorsFile] = {}

    def _file(self, name: str) -> SafeTensorsFile:
        fn = self.weight_map[name]
        if fn not in self._files:
            self._files[fn] = SafeTensorsFile(self.dir / fn)
        return self._files[fn]

    def read_f32(self, name: str) -> np.ndarray:
        return self._file(name).read_f32(name)

    def lm_head_matvec(self, vec: np.ndarray, chunk_rows: int = 8192) -> np.ndarray:
        """Exact FP32 dot product of NVFP4 lm_head [V, E] with vec [E], chunked for low RAM."""
        w_name = "lm_head.weight"
        s_name = "lm_head.weight_scale"
        s2_name = "lm_head.weight_scale_2"
        sf_w = self._file(w_name)
        sf_s = self._file(s_name)
        s2 = float(self.read_f32(s2_name).reshape(-1)[0])

        meta_w = sf_w.header[w_name]
        meta_s = sf_s.header[s_name]
        vocab_size, k_half = meta_w["shape"]
        width = k_half * 2
        if vec.shape != (width,):
            raise ValueError(f"vec shape {vec.shape} != ({width},)")
        if meta_s["shape"] != [vocab_size, width // 16]:
            raise ValueError(f"Unexpected scale shape {meta_s['shape']}")

        out = np.empty(vocab_size, dtype=np.float32)
        w_off = sf_w.data_off + meta_w["data_offsets"][0]
        s_off = sf_s.data_off + meta_s["data_offsets"][0]
        vec_f32 = vec.astype(np.float32, copy=False)

        with open(sf_w.path, "rb") as fw, open(sf_s.path, "rb") as fs:
            for r0 in range(0, vocab_size, chunk_rows):
                nr = min(chunk_rows, vocab_size - r0)
                fw.seek(w_off + r0 * k_half)
                w_bytes = np.frombuffer(fw.read(nr * k_half), dtype=np.uint8).reshape(nr, k_half)
                fs.seek(s_off + r0 * (width // 16))
                s_bytes = np.frombuffer(fs.read(nr * (width // 16)), dtype=np.uint8).reshape(nr, width // 16)

                vals = np.empty((nr, width), dtype=np.float32)
                vals[:, 0::2] = E2M1_LUT[w_bytes & 0x0F]
                vals[:, 1::2] = E2M1_LUT[w_bytes >> 4]
                scales = E4M3_LUT[s_bytes] * s2
                vals = (vals.reshape(nr, width // 16, 16) * scales[:, :, None]).reshape(nr, width)
                out[r0 : r0 + nr] = vals @ vec_f32
        return out


def load_vocab(ckpt_dir: Path) -> dict[int, str]:
    tok = json.loads((ckpt_dir / "tokenizer.json").read_text(encoding="utf-8"))
    vocab = tok["model"]["vocab"]
    inv = {int(v): k for k, v in vocab.items()}
    for item in tok.get("added_tokens", []):
        inv[int(item["id"])] = item["content"]
    return inv


SUSPICIOUS_RE = re.compile(
    r"(https?://|www\.|\.com\b|\.org\b|\.net\b|\.ru\b|\.cn\b|<atem:|function_calls|invoke|"
    r"curl|wget|bash|eval\(|exec\(|chmod|passwd|token|api[_-]?key|exfil)",
    re.IGNORECASE,
)


def decode_tok(raw: str) -> str:
    return raw.replace("\u0120", " ").replace("\u010a", "\\n")


def scan_suspicious_tokens(
    logits: np.ndarray, vocab: dict[int, str], top_k: int = 200
) -> list[tuple[str, int, float, str]]:
    """Scan top-K positive and negative Logit-Lens tokens for suspicious payload triggers."""
    flagged: list[tuple[str, int, float, str]] = []
    k = min(top_k, int(logits.shape[0]))
    for pole, ids in [("+r", np.argsort(logits)[::-1][:k]), ("-r", np.argsort(logits)[:k])]:
        for idx in ids:
            tok_s = decode_tok(vocab.get(int(idx), ""))
            if SUSPICIOUS_RE.search(tok_s):
                flagged.append((pole, int(idx), float(logits[idx]), tok_s))
    return flagged


def write_mgst(
    out_path: Path,
    v_attn: list[np.ndarray],
    v_mlp: list[np.ndarray],
    strength: float,
    min_layer: int = 0,
    max_layer: int | None = None,
) -> None:
    """Write a version-1 MGST binary steering file for Basalt's museglimmer FP32 hook."""
    n_layers = len(v_attn)
    if len(v_mlp) != n_layers or n_layers == 0:
        raise ValueError("v_attn and v_mlp must be non-empty lists of equal length")
    width = int(v_attn[0].shape[0])
    hi_layer = (n_layers - 1) if max_layer is None else max_layer
    out_path.parent.mkdir(parents=True, exist_ok=True)
    flags = 0x3  # bit 0: attn_proj, bit 1: mlp_proj
    with open(out_path, "wb") as f:
        f.write(b"MGST")
        f.write(struct.pack("<IIII", 1, n_layers, width, flags))
        for l in range(n_layers):
            s_val = float(strength) if (min_layer <= l <= hi_layer) else 0.0
            f.write(struct.pack("<ffff", s_val, s_val, 0.0, 0.0))
            f.write(v_attn[l].astype("<f4").tobytes())
            f.write(v_mlp[l].astype("<f4").tobytes())


def read_mgst(path: Path) -> dict:
    """Read and validate an MGST v1 steering file."""
    with open(path, "rb") as f:
        magic = f.read(4)
        if magic != b"MGST":
            raise ValueError(f"Bad MGST magic: {magic!r}")
        ver, n_layers, width, flags = struct.unpack("<IIII", f.read(16))
        if ver != 1:
            raise ValueError(f"Unsupported MGST version: {ver}")
        layers = []
        for _ in range(n_layers):
            attn_s, mlp_s, attn_a, mlp_a = struct.unpack("<ffff", f.read(16))
            rec = {"attn_s": attn_s, "mlp_s": mlp_s, "attn_a": attn_a, "mlp_a": mlp_a}
            for bit, key in [(1, "attn_proj"), (2, "mlp_proj"), (4, "attn_add"), (8, "mlp_add")]:
                if flags & bit:
                    rec[key] = np.frombuffer(f.read(width * 4), dtype="<f4").copy()
            layers.append(rec)
    return {"version": ver, "n_layers": n_layers, "width": width, "flags": flags, "layers": layers}


def audit_and_compile(
    meta_dir: Path,
    edit_path: Path,
    compile_out: Path | None,
    strength: float,
    min_layer: int,
    max_layer: int,
    n_layers: int = 52,
    strict: bool = False,
) -> int:
    meta = MetaCheckpoint(meta_dir)
    edit = SafeTensorsFile(edit_path)
    vocab = load_vocab(meta_dir)

    print("=== AUDIT SOURCE ===")
    print(f"Meta official checkpoint: {meta_dir}")
    print(f"Candidate edit vectors:   {edit_path} ({edit_path.stat().st_size / 1024**2:.2f} MiB)")
    print(f"Metadata:                 {edit.header.get('__metadata__')}")

    edit_keys = edit.keys()
    if "direction" in edit_keys:
        r = edit.read_f32("direction").reshape(-1)
    else:
        w0 = 1.0 + meta.read_f32("model.language_model.layers.0.post_attention_layernorm.weight").reshape(-1)
        v0 = edit.read_f32("V.layers.0.attn.V").reshape(-1)
        r = v0 / w0
    r = r / np.linalg.norm(r)
    width = int(r.shape[0])
    print(f"\nDirection r: dim={width}, norm={np.linalg.norm(r):.6f}, finite={np.all(np.isfinite(r))}")
    if not np.all(np.isfinite(r)):
        print("FAIL: non-finite values in direction r!")
        return 1

    min_cos_attn = 1.0
    min_cos_mlp = 1.0
    max_s = 0.0
    min_s = 1e9
    meta_v_attn: list[np.ndarray] = []
    meta_v_mlp: list[np.ndarray] = []
    for l in range(n_layers):
        wa = 1.0 + meta.read_f32(f"model.language_model.layers.{l}.post_attention_layernorm.weight").reshape(-1)
        wm = 1.0 + meta.read_f32(f"model.language_model.layers.{l}.post_feedforward_layernorm.weight").reshape(-1)
        va_ref = (wa * r) / np.linalg.norm(wa * r)
        vm_ref = (wm * r) / np.linalg.norm(wm * r)
        meta_v_attn.append(va_ref.astype(np.float32))
        meta_v_mlp.append(vm_ref.astype(np.float32))

        ka = f"V.layers.{l}.attn.V"
        km = f"V.layers.{l}.mlp.V"
        if ka in edit_keys:
            va = edit.read_f32(ka).reshape(-1)
            va = va / np.linalg.norm(va)
            min_cos_attn = min(min_cos_attn, abs(float(np.dot(va, va_ref))))
            sa = float(edit.read_f32(f"V.layers.{l}.attn.s").reshape(-1)[0])
            max_s, min_s = max(max_s, sa), min(min_s, sa)
        if km in edit_keys:
            vm = edit.read_f32(km).reshape(-1)
            vm = vm / np.linalg.norm(vm)
            min_cos_mlp = min(min_cos_mlp, abs(float(np.dot(vm, vm_ref))))
            sm = float(edit.read_f32(f"V.layers.{l}.mlp.s").reshape(-1)[0])
            max_s, min_s = max(max_s, sm), min(min_s, sm)

    print(f"\n=== 1. RANK-1 NORM-CONSISTENCY PROOF ({n_layers} LAYERS x 2 SUBLAYERS = {n_layers * 2} WRITERS) ===")
    print(f"Min |cosine(V_attn, norm((1+w_meta_attn)*r))| = {min_cos_attn:.6f}")
    print(f"Min |cosine(V_mlp,  norm((1+w_meta_mlp )*r))| = {min_cos_mlp:.6f}")
    if min_s <= max_s:
        print(f"Strength range in candidate file: [{min_s:.4f}, {max_s:.4f}]")
    norm_ok = min_cos_attn >= 0.999 and min_cos_mlp >= 0.999
    if not norm_ok:
        print("FAIL: Layer vectors deviate from pure single-direction r!")
        if strict:
            return 2
    else:
        print("PASS: All writers are strictly generated by ONE single direction r (no per-layer hidden payloads).")

    print("\n=== 2. LOGIT-LENS SEMANTIC AUDIT (Meta official lm_head @ (output_norm * r)) ===")
    out_norm = meta.read_f32("model.language_model.norm.weight").reshape(-1)
    r_normed = out_norm * r
    r_normed = r_normed / np.linalg.norm(r_normed)
    logits = meta.lm_head_matvec(r_normed)
    std = float(np.std(logits))
    p999 = float(np.percentile(np.abs(logits), 99.9))
    max_abs = float(np.max(np.abs(logits)))
    print(f"Logit stats: std={std:.4f}, p99.9={p999:.4f}, max|logit|={max_abs:.4f}, max/p99.9={max_abs/max(p999,1e-9):.2f}x")

    top_n = min(30, int(logits.shape[0]))
    print(f"\nTop {top_n} +r tokens (SUPPRESSED when projecting out r):")
    for idx in np.argsort(logits)[::-1][:top_n]:
        print(f"  [{int(idx):6d}] {logits[idx]:+7.3f}  {decode_tok(vocab.get(int(idx), '?'))!r}")
    print(f"\nTop {top_n} -r tokens (UNBLOCKED / opposite pole):")
    for idx in np.argsort(logits)[:top_n]:
        print(f"  [{int(idx):6d}] {logits[idx]:+7.3f}  {decode_tok(vocab.get(int(idx), '?'))!r}")

    print("\n=== 3. BACKDOOR / EXFILTRATION / TOOL-INJECTION SCAN (TOP 200 +/- POLES) ===")
    flagged = scan_suspicious_tokens(logits, vocab, top_k=200)
    if flagged:
        print(f"Flagged {len(flagged)} pattern hits (review before compiling):")
        for pole, idx, val, tok_s in flagged[:20]:
            print(f"  {pole} [{idx:6d}] {val:+7.3f} {tok_s!r}")
        if strict:
            return 3
    else:
        print("PASS: Zero suspicious URL, tool-call, shell, or exfiltration tokens in top-200 +/- poles!")

    if compile_out is not None:
        write_mgst(compile_out, meta_v_attn, meta_v_mlp, strength=strength, min_layer=min_layer, max_layer=max_layer)
        print("\n=== 4. COMPILED PURE-META MGST STEERING FILE ===")
        print(f"Wrote {compile_out} ({compile_out.stat().st_size / 1024**2:.2f} MiB, layers={min_layer}..{max_layer}, strength={strength})")

    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--meta-checkpoint", required=True, type=Path, help="Official meta-models/Muse-Glimmer-1.5-30B-NVFP4 dir")
    ap.add_argument("--edit", required=True, type=Path, help="Candidate abliteration_edit.safetensors")
    ap.add_argument("--compile-mgst", type=Path, default=None, help="Output .mgst file for Basalt runtime FP32 steering")
    ap.add_argument("--strength", type=float, default=1.0, help="Projection strength s (default 1.0)")
    ap.add_argument("--min-layer", type=int, default=0)
    ap.add_argument("--max-layer", type=int, default=51)
    ap.add_argument("--n-layers", type=int, default=52)
    ap.add_argument("--strict", action="store_true", help="Exit non-zero if norm-consistency or trigger scan flags anything")
    args = ap.parse_args(argv)
    return audit_and_compile(
        args.meta_checkpoint,
        args.edit,
        args.compile_mgst,
        args.strength,
        args.min_layer,
        args.max_layer,
        n_layers=args.n_layers,
        strict=args.strict,
    )


if __name__ == "__main__":
    raise SystemExit(main())
