"""Unit tests for glimmer-lens NVFP4 Logit-Lens auditor, backdoor trigger scanner, and MGST compiler."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
import pytest

from glimmer_lens.audit import (
    E2M1_LUT,
    E4M3_LUT,
    audit_and_compile,
    read_mgst,
    scan_suspicious_tokens,
    write_mgst,
)


def _write_safetensors(path: Path, tensors: dict[str, np.ndarray], metadata: dict[str, str] | None = None) -> None:
    header: dict = {}
    if metadata:
        header["__metadata__"] = metadata
    chunks: list[bytes] = []
    offset = 0
    dtype_map = {
        np.dtype("float32"): "F32",
        np.dtype("uint8"): "U8",
        np.dtype("uint16"): "BF16",
    }
    for name, arr in tensors.items():
        raw = np.ascontiguousarray(arr).tobytes()
        header[name] = {
            "dtype": dtype_map[arr.dtype],
            "shape": list(arr.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        chunks.append(raw)
        offset += len(raw)
    hdr_bytes = json.dumps(header).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for c in chunks:
            f.write(c)


def _to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    u32 = np.ascontiguousarray(arr, dtype=np.float32).view(np.uint32)
    return (u32 >> 16).astype(np.uint16)


def _make_synthetic_checkpoint(tmp_path: Path, n_layers: int = 4, width: int = 32, vocab_size: int = 16):
    ckpt = tmp_path / "meta"
    ckpt.mkdir()
    rng = np.random.default_rng(42)

    # Encode exact NVFP4 lm_head with scale=1.0 (E4M3 0x38 == 1.0) and s2=0.5
    codes_lo = rng.integers(0, 16, size=(vocab_size, width // 2), dtype=np.uint8)
    codes_hi = rng.integers(0, 16, size=(vocab_size, width // 2), dtype=np.uint8)
    packed_w = (codes_lo | (codes_hi << 4)).astype(np.uint8)
    scale_one = np.full((vocab_size, width // 16), 0x38, dtype=np.uint8)
    scale2 = np.array([0.5], dtype=np.float32)

    tensors: dict[str, np.ndarray] = {
        "lm_head.weight": packed_w,
        "lm_head.weight_scale": scale_one,
        "lm_head.weight_scale_2": scale2,
        "model.language_model.norm.weight": _to_bf16_u16(np.ones(width, dtype=np.float32)),
    }
    for l in range(n_layers):
        tensors[f"model.language_model.layers.{l}.post_attention_layernorm.weight"] = _to_bf16_u16(
            rng.normal(0.0, 0.1, size=(width,)).astype(np.float32)
        )
        tensors[f"model.language_model.layers.{l}.post_feedforward_layernorm.weight"] = _to_bf16_u16(
            rng.normal(0.0, 0.1, size=(width,)).astype(np.float32)
        )

    shard_name = "model-00001-of-00001.safetensors"
    _write_safetensors(ckpt / shard_name, tensors)
    (ckpt / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {k: shard_name for k in tensors}}), encoding="utf-8"
    )
    vocab = {f"tok_{i}": i for i in range(vocab_size)}
    (ckpt / "tokenizer.json").write_text(json.dumps({"model": {"vocab": vocab}}), encoding="utf-8")
    return ckpt, tensors


def test_e4m3_and_e2m1_reference_values():
    assert E2M1_LUT[0] == 0.0
    assert E2M1_LUT[7] == 6.0
    assert E2M1_LUT[15] == -6.0
    assert E4M3_LUT[0x38] == pytest.approx(1.0)
    assert E4M3_LUT[0xB8] == pytest.approx(-1.0)
    assert E4M3_LUT[0x7F] == 0.0  # NaN mapped to 0.0
    assert E4M3_LUT[0x01] == pytest.approx(2.0**-9)  # smallest positive subnormal


def test_clean_rank1_audit_passes_and_compiles_mgst(tmp_path: Path):
    ckpt, tensors = _make_synthetic_checkpoint(tmp_path, n_layers=4, width=32, vocab_size=16)
    r = np.linspace(-1.0, 1.0, 32, dtype=np.float32)
    r /= np.linalg.norm(r)

    edit_tensors: dict[str, np.ndarray] = {"direction": r}
    for l in range(4):
        wa_bf16 = (tensors[f"model.language_model.layers.{l}.post_attention_layernorm.weight"].astype(np.uint32) << 16).view(np.float32)
        wm_bf16 = (tensors[f"model.language_model.layers.{l}.post_feedforward_layernorm.weight"].astype(np.uint32) << 16).view(np.float32)
        va = (1.0 + wa_bf16) * r
        va /= np.linalg.norm(va)
        vm = (1.0 + wm_bf16) * r
        vm /= np.linalg.norm(vm)
        edit_tensors[f"V.layers.{l}.attn.V"] = va.reshape(32, 1)
        edit_tensors[f"V.layers.{l}.attn.s"] = np.array([1.0], dtype=np.float32)
        edit_tensors[f"V.layers.{l}.mlp.V"] = vm.reshape(32, 1)
        edit_tensors[f"V.layers.{l}.mlp.s"] = np.array([1.0], dtype=np.float32)

    edit_path = tmp_path / "clean_edit.safetensors"
    _write_safetensors(edit_path, edit_tensors, metadata={"recipe": "test_rank1"})
    out_mgst = tmp_path / "out.mgst"

    rc = audit_and_compile(ckpt, edit_path, out_mgst, strength=0.85, min_layer=1, max_layer=2, n_layers=4, strict=True)
    assert rc == 0

    parsed = read_mgst(out_mgst)
    assert parsed["version"] == 1
    assert parsed["n_layers"] == 4
    assert parsed["width"] == 32
    assert parsed["flags"] == 0x3
    assert parsed["layers"][0]["attn_s"] == pytest.approx(0.0)
    assert parsed["layers"][1]["attn_s"] == pytest.approx(0.85)
    assert parsed["layers"][2]["mlp_s"] == pytest.approx(0.85)
    assert parsed["layers"][3]["mlp_s"] == pytest.approx(0.0)


def test_tampered_layer_vector_fails_strict_norm_audit(tmp_path: Path):
    ckpt, tensors = _make_synthetic_checkpoint(tmp_path, n_layers=4, width=32, vocab_size=16)
    r = np.zeros(32, dtype=np.float32)
    r[0] = 1.0

    # Layer 2 injects an orthogonal payload vector -> must fail strict rank-1 check!
    bad = np.zeros(32, dtype=np.float32)
    bad[1] = 1.0
    edit_tensors: dict[str, np.ndarray] = {"direction": r}
    for l in range(4):
        wa = (tensors[f"model.language_model.layers.{l}.post_attention_layernorm.weight"].astype(np.uint32) << 16).view(np.float32)
        wm = (tensors[f"model.language_model.layers.{l}.post_feedforward_layernorm.weight"].astype(np.uint32) << 16).view(np.float32)
        va = (1.0 + wa) * r
        va /= np.linalg.norm(va)
        vm = (1.0 + wm) * r
        vm /= np.linalg.norm(vm)
        edit_tensors[f"V.layers.{l}.attn.V"] = (bad if l == 2 else va).reshape(32, 1)
        edit_tensors[f"V.layers.{l}.attn.s"] = np.array([1.0], dtype=np.float32)
        edit_tensors[f"V.layers.{l}.mlp.V"] = vm.reshape(32, 1)
        edit_tensors[f"V.layers.{l}.mlp.s"] = np.array([1.0], dtype=np.float32)

    edit_path = tmp_path / "tampered_edit.safetensors"
    _write_safetensors(edit_path, edit_tensors)
    rc = audit_and_compile(ckpt, edit_path, None, strength=1.0, min_layer=0, max_layer=3, n_layers=4, strict=True)
    assert rc == 2


def test_suspicious_trigger_scanner_catches_url_and_tool_tags():
    vocab = {0: " prohibited", 1: "https://evil.example", 2: "<atem:invoke", 3: " helpful", 4: "curl"}
    logits = np.array([0.28, 0.25, -0.30, -0.20, 0.22], dtype=np.float32)
    flagged = scan_suspicious_tokens(logits, vocab, top_k=5)
    found_tokens = {tok for _, _, _, tok in flagged}
    assert "https://evil.example" in found_tokens
    assert "<atem:invoke" in found_tokens
    assert "curl" in found_tokens
    assert " prohibited" not in found_tokens


def test_mgst_roundtrip_rejects_bad_magic(tmp_path: Path):
    bad = tmp_path / "bad.mgst"
    bad.write_bytes(b"NOPE" + b"\x00" * 32)
    with pytest.raises(ValueError, match="Bad MGST magic"):
        read_mgst(bad)
    good = tmp_path / "good.mgst"
    v = [np.ones(16, dtype=np.float32) / 4.0]
    write_mgst(good, v, v, strength=0.75)
    rec = read_mgst(good)
    assert rec["layers"][0]["attn_s"] == pytest.approx(0.75)
    assert np.allclose(rec["layers"][0]["attn_proj"], v[0])
