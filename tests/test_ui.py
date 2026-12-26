from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import numpy as np

from glimmer_lens.audit import write_mgst
from glimmer_lens.rewire import read_mgst_any
from glimmer_lens.ui_server import (
    K_MAX_EDITS,
    L51_PROTECTED_ENTROPY,
    MGTL_HEADER,
    MGTL_LAYER_FMT,
    MGTL_MAGIC,
    MicroscopeState,
    decode_bpe_utf8,
    make_handler,
    read_telemetry_frame,
)


def _make_fake_atlas(path: Path, n_layers: int = 4, width: int = 16) -> Path:
    atlas = {
        "pack": "Test-Glimmer-NVFP4.basalt",
        "n_layers": n_layers,
        "width": width,
        "total_mlp_neurons_scanned": 1038336,
        "outlier_backdoor_alerts": 0,
        "concept_neurons": {
            "verify_logic": [
                {
                    "layer": 2,
                    "neuron": 7,
                    "cos": 0.31,
                    "norm": 1.2,
                    "logit_lens": {
                        "top_pos": [["Ġtherefore", 2.4], ["åĽłæŃ¤", 1.9]],
                        "top_neg": [["Ġmaybe", -1.1]],
                    },
                }
            ],
            "overthinking": [
                {
                    "layer": 1,
                    "neuron": 5,
                    "cos": 0.28,
                    "norm": 1.1,
                    "logit_lens": {
                        "top_pos": [["ĠActually", 2.1], ["Ġwait", 1.8]],
                        "top_neg": [["Ġdone", -0.9]],
                    },
                },
                # Ensure protected L51 neuron is filtered even if present in atlas
                {
                    "layer": 51,
                    "neuron": next(iter(L51_PROTECTED_ENTROPY)),
                    "cos": 0.99,
                    "norm": 2.5,
                    "logit_lens": {"top_pos": [["x", 1.0]], "top_neg": []},
                },
            ],
        },
    }
    path.write_text(json.dumps(atlas), encoding="utf-8")
    return path


def test_mgtl_struct_sizes_and_parser(tmp_path: Path) -> None:
    # Must match C++ TelemetryHeader (64B) and TelemetryLayer (1032B) exactly.
    assert MGTL_HEADER.size == 64
    assert MGTL_LAYER_FMT.size == 1032

    frame_path = tmp_path / "telemetry.bin"
    assert read_telemetry_frame(frame_path) is None

    # Adversarial: truncated / wrong magic
    frame_path.write_bytes(b"NOPE" + b"\x00" * 60)
    assert read_telemetry_frame(frame_path) is None

    n_layers = 3
    hdr = MGTL_HEADER.pack(MGTL_MAGIC, 1, 42, 1700000000000000, n_layers, K_MAX_EDITS, 991, 0, 123456, 0, 0)
    layers_bytes = bytearray()
    for l in range(n_layers):
        idxs = [0] * K_MAX_EDITS
        gains = [0.0] * K_MAX_EDITS
        raws = [0.0] * K_MAX_EDITS
        effs = [0.0] * K_MAX_EDITS
        cnt = 0
        if l == 2:
            cnt = 1
            idxs[0] = 7
            gains[0] = 0.5
            raws[0] = 2.5
            effs[0] = 1.25
        layers_bytes.extend(MGTL_LAYER_FMT.pack(cnt, 0, *idxs, *gains, *raws, *effs))

    frame_path.write_bytes(hdr + bytes(layers_bytes))
    parsed = read_telemetry_frame(frame_path)
    assert parsed is not None
    assert parsed["seq"] == 42
    assert parsed["last_token"] == 991
    assert parsed["neurons"]["L2:N7"] == {"gain": 0.5, "raw": 2.5, "eff": 1.25}


def test_decode_bpe_utf8() -> None:
    assert decode_bpe_utf8("Ġtherefore") == " therefore"
    assert decode_bpe_utf8("åĽłæŃ¤") == "因此"
    assert decode_bpe_utf8("<|reserved_special_token_1|>") == "<|reserved_special_token_1|>"


def test_microscope_state_and_http_api(tmp_path: Path) -> None:
    atlas_p = _make_fake_atlas(tmp_path / "atlas.json", n_layers=4, width=16)
    base_mgst = tmp_path / "base.mgst"
    vec = [np.ones(16, dtype=np.float32) / 4.0 for _ in range(4)]
    write_mgst(base_mgst, vec, vec, strength=1.0)

    active_mgst = tmp_path / "active.mgst"
    telem_p = tmp_path / "telem.bin"
    bench_p = tmp_path / "bench.json"
    preset_dir = tmp_path / "presets"
    preset_dir.mkdir()
    write_mgst(preset_dir / "cand_demo.mgst", vec, vec, strength=0.75)
    frontier_p = tmp_path / "frontier_report.json"
    frontier_p.write_text(json.dumps({
        "ts": "2026-12-26T00:00:00Z",
        "cast_domain_gate": True,
        "selected_winner": "cand2_cast_alphaedit_caa",
        "baseline_dev": {"passed": 26, "total": 40},
        "baseline_held": {"passed": 29, "total": 40},
        "winner_held": {"passed": 29, "total": 40},
        "statistical_gate": {"promote": False, "forward_kl": 0.0064, "held_token_perm": {"mean_diff": -66.3, "p_two_sided": 0.059}},
        "sealed_ood_certification": {"ood_token_perm": {"mean_diff": -42.3, "p_two_sided": 0.034}},
        "dev_candidates": [{"name": "cand2_cast_alphaedit_caa", "dev": {"passed": 28, "total": 40}, "mdl": {"total_bits": 1191.4}, "kl": {"forward_kl": 0.0064}, "cast_live_kl": {"stem_to_arc_ratio": 4.25}}],
    }), encoding="utf-8")

    state = MicroscopeState(
        atlas_path=atlas_p,
        base_refusal_mgst=base_mgst,
        active_mgst=active_mgst,
        telemetry_path=telem_p,
        basalt_host="127.0.0.1",
        basalt_port=1,
        api_key="",
        caa_dir=None,
        bench_log_path=bench_p,
        preset_dir=preset_dir,
        frontier_report_path=frontier_p,
    )
    # Protected L51 neuron must be excluded
    assert len(state.neurons) == 2
    assert all(not (n["layer"] == 51 and n["neuron"] in L51_PROTECTED_ENTROPY) for n in state.neurons)

    res = state.apply_rewire(refusal_scale=0.85, neuron_gains={"L1:N5": 0.4}, actor="test", note="damp L1:N5")
    assert res["ok"] is True
    assert active_mgst.exists()
    mg = read_mgst_any(active_mgst)
    assert mg["version"] == 3
    # Both watched neurons emitted (one at 0.4, one at 1.0 for live telemetry)
    assert dict(mg["layers"][1]["mlp_neurons"])[5] == 0.4000000059604645 or abs(dict(mg["layers"][1]["mlp_neurons"])[5] - 0.4) < 1e-5
    assert abs(dict(mg["layers"][2]["mlp_neurons"])[7] - 1.0) < 1e-5
    assert abs(mg["layers"][0]["attn_proj_scales"][0] - 0.85) < 1e-5

    # Spin up live HTTP server on ephemeral port 0
    ui_html = Path(__file__).resolve().parents[1] / "src" / "glimmer_lens" / "ui_index.html"
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(state, ui_html.read_bytes()))
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        base = f"http://127.0.0.1:{port}"
        with urllib.request.urlopen(f"{base}/") as r:
            assert r.status == 200
            body = r.read()
            assert b"Glimmer Microscope" in body
            assert b"MGST v3 Circuit" in body
        with urllib.request.urlopen(f"{base}/api/atlas") as r:
            snap = json.loads(r.read().decode("utf-8"))
            assert len(snap["neurons"]) == 2
            assert abs(snap["state"]["neuron_gains"]["L1:N5"] - 0.4) < 1e-6
            assert snap["mgst_v3"]["present"] is True
            assert snap["mgst_v3"]["version"] == 3
            assert snap["mgst_v3"]["edited_neurons"] == 1
            assert len(snap["presets"]) == 1
            assert snap["frontier_summary"]["selected_winner"] == "cand2_cast_alphaedit_caa"

        # Adversarial check: path traversal in /api/load-preset MUST be rejected (HTTP 400)
        bad_req = urllib.request.Request(
            f"{base}/api/load-preset",
            data=json.dumps({"name": "../base.mgst"}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            urllib.request.urlopen(bad_req)
            raise AssertionError("Expected HTTP 400 on path traversal preset name")
        except urllib.error.HTTPError as exc:
            assert exc.code == 400

        # Valid 1-click preset swap
        good_req = urllib.request.Request(
            f"{base}/api/load-preset",
            data=json.dumps({"name": "cand_demo.mgst"}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(good_req) as r:
            out_p = json.loads(r.read().decode("utf-8"))
            assert out_p["ok"] is True
            assert out_p["mgst_v3"]["present"] is True

        req = urllib.request.Request(
            f"{base}/api/restore-best",
            data=b"{}",
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req) as r:
            out = json.loads(r.read().decode("utf-8"))
            assert out["ok"] is True
        assert abs(state.neuron_gains["L1:N5"] - 1.0) < 1e-6
    finally:
        srv.shutdown()
        srv.server_close()
