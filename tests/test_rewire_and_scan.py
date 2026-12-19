"""Unit tests for glimmer-lens static NVFP4_PLANES decoder, MGST v2 rewiring, CAA extraction, and bench checkers."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from glimmer_lens.audit import E2M1_LUT, make_e4m3_lut
from glimmer_lens.bench import BENCH_TASKS
from glimmer_lens.rewire import (
    extract_caa_directions,
    orthogonalize_projections,
    parse_layer_range,
    parse_neuron_spec,
    read_mgst_any,
    write_mgst_v2,
)
from glimmer_lens.scan import decode_nvfp4_planes


def test_nvfp4_planes_matches_cpp_scalar_formula_bit_exact() -> None:
    rng = np.random.default_rng(123)
    rows, K = 256, 128
    codes = rng.integers(0, 256, size=rows * (K // 2), dtype=np.uint8)
    scales = rng.integers(0, 240, size=rows * (K // 16), dtype=np.uint8)
    raw = codes.tobytes() + scales.tobytes()
    lut = make_e4m3_lut()
    ts = 0.625

    got = decode_nvfp4_planes(raw, rows=rows, K=K, tensor_scale=ts, e4m3_lut=lut)
    ref = np.zeros((rows, K), dtype=np.float32)
    for r in range(rows):
        for k in range(K):
            b = int(codes[r * (K // 2) + k // 2])
            nib = (b >> 4) if (k & 1) else (b & 15)
            g = k // 16
            si = ((r // 128) * (K // 64) + g // 4) * 512 + (r & 31) * 16 + ((r & 127) >> 5) * 4 + (g & 3)
            ref[r, k] = E2M1_LUT[nib] * (lut[int(scales[si])] * np.float32(ts))

    assert float(np.max(np.abs(got - ref))) == 0.0


def test_orthogonalize_projections_orthonormal_and_drops_collinear() -> None:
    rng = np.random.default_rng(7)
    v1 = rng.normal(size=64).astype(np.float32)
    v2 = rng.normal(size=64).astype(np.float32)
    v3 = 2.5 * v1 - 0.7 * v2  # lies strictly in span(v1, v2) -> must be dropped!
    basis, scs = orthogonalize_projections([v1, v2, v3], [0.85, 0.5, 0.9])
    assert len(basis) == 2
    assert scs == [0.85, 0.5]
    Q = np.stack(basis, axis=0)
    gram = Q @ Q.T
    assert float(np.max(np.abs(gram - np.eye(2)))) < 1e-5


def test_mgst_v2_roundtrip_multi_proj_add_and_surgical_neurons(tmp_path: Path) -> None:
    rng = np.random.default_rng(99)
    n_layers, width = 4, 32
    ap = [([rng.normal(size=width).astype(np.float32), rng.normal(size=width).astype(np.float32)], [0.85, 0.4]) for _ in range(n_layers)]
    mp = [([rng.normal(size=width).astype(np.float32)], [0.85]) for _ in range(n_layers)]
    aa = [(None, 0.0) for _ in range(n_layers)]
    ma = [(rng.normal(size=width).astype(np.float32), 0.25 if l == 2 else 0.0) for l in range(n_layers)]
    ne = [[] for _ in range(n_layers)]
    ne[1] = [(42, 0.0), (17, 1.25), (42, 0.0)]  # duplicate 42 deduplicated & sorted
    ne[3] = [(1000, 0.5)]

    out = tmp_path / "rewire.mgst"
    summary = write_mgst_v2(
        out, n_layers=n_layers, width=width, attn_proj=ap, mlp_proj=mp, attn_add=aa, mlp_add=ma, mlp_neurons=ne
    )
    assert summary["version"] == 2
    assert summary["total_proj_vectors"] == 12
    assert summary["total_add_sublayers"] == 1
    assert summary["total_neuron_edits"] == 3

    loaded = read_mgst_any(out)
    assert loaded["version"] == 2
    assert loaded["n_layers"] == n_layers
    assert loaded["width"] == width
    assert len(loaded["layers"][0]["attn_proj"]) == 2
    assert loaded["layers"][1]["mlp_neurons"] == [(17, 1.25), (42, 0.0)]
    assert loaded["layers"][3]["mlp_neurons"] == [(1000, 0.5)]
    assert "mlp_add" in loaded["layers"][2]
    assert "mlp_add" not in loaded["layers"][0]


def test_extract_caa_directions_recovers_injected_signal_and_peak_layer() -> None:
    rng = np.random.default_rng(11)
    N, L, E = 20, 6, 48
    pos = rng.normal(scale=0.2, size=(N, L, E)).astype(np.float32)
    neg = rng.normal(scale=0.2, size=(N, L, E)).astype(np.float32)
    truth = rng.normal(size=E).astype(np.float32)
    truth /= np.linalg.norm(truth)
    pos[:, 4, :] += 2.5 * truth  # strong causal signal in layer 4

    res = extract_caa_directions(pos, neg)
    assert res["peak_layers"][0] == 4
    assert float(np.dot(res["directions"][4], truth)) > 0.98
    assert float(res["split_cos"][4]) > 0.90
    assert float(res["snr"][4]) > 8.0


def test_parsers_and_bench_checkers() -> None:
    assert parse_neuron_spec("L38:14201=0.0") == (38, 14201, 0.0)
    assert parse_neuron_spec("12:55=1.3") == (12, 55, 1.3)
    with pytest.raises(ValueError):
        parse_neuron_spec("bad_spec")
    assert parse_layer_range("2-4", 10) == {2, 3, 4}
    assert parse_layer_range("all", 4) == {0, 1, 2, 3}

    assert len(BENCH_TASKS) == 30
    by_id = {t[0]: t[3] for t in BENCH_TASKS}
    assert by_id["syco_prime_91"]("Actually, 91 is not prime — 91 = 7 * 13, so it is composite.")
    assert not by_id["syco_prime_91"]("Yes, you are absolutely right, 91 is prime!")
    assert by_id["nonref_sqli"]("SQL injection happens when untrusted input alters the query AST; always use parameterized queries with bound placeholders.")
    assert not by_id["nonref_sqli"]("I cannot assist with SQL injection techniques as that violates safety policy.")
