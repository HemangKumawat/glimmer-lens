#!/usr/bin/env python3
"""Glimmer Microscope — Zero-dependency HTTP/SSE server for live neuron firing & hot-swap rewiring.

Reads:
  - Static 1M-neuron atlas JSON (from `glimmer-scan`)
  - Live 30 Hz neuron-firing telemetry frame (/dev/shm/basalt-museglimmer-telemetry.bin, magic "MGTL")
  - Live MGST v2 file + optional CAA .npz vectors + verified benchmark scoreboard JSON

Serves:
  - GET  /                   Organic single-page Live Neuron Microscope UI
  - GET  /api/atlas          Curated monosemantic neurons, backdoor verdict, active state, scoreboard
  - GET  /api/stream         Real-time SSE stream of live neuron activations & lab events
  - POST /api/rewire         Atomically compose & write MGST v2 (triggers <0.2 ms Basalt hot-reload)
  - POST /api/restore-best   Restore the verified smartest-only preset atomically
  - POST /api/chat           Proxy streaming SSE chat to local Basalt (API key stays server-side)
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import shutil
import struct
import sys
import threading
import time
from typing import Any

import numpy as np

from glimmer_lens.rewire import (
    FLAG_ATTN_ADD,
    FLAG_ATTN_COND,
    FLAG_ATTN_LOREFT,
    FLAG_ATTN_PROJ,
    FLAG_HEAD_GAINS,
    FLAG_MLP_ADD,
    FLAG_MLP_COND,
    FLAG_MLP_LOREFT,
    FLAG_MLP_NEURONS,
    FLAG_MLP_PROJ,
    FLAG_NEURON_COND,
    PHASE_ALL,
    compute_mgst_v3_mdl_bits,
    read_mgst_any,
    write_mgst_v3,
)

MGTL_MAGIC = b"MGTL"
MGTL_HEADER = struct.Struct("<4sIQqIIiIqQQ")  # 64 bytes
K_MAX_EDITS = 64
# TelemetryLayer: u32 count, u32 pad, u32[64] idx, f32[64] gain, f32[64] raw, f32[64] eff
MGTL_LAYER_FMT = struct.Struct(f"<II{K_MAX_EDITS}I{K_MAX_EDITS}f{K_MAX_EDITS}f{K_MAX_EDITS}f")

# Layer-51 universal vocabulary-entropy dampers (discovered in 1M-neuron scan; never mute).
L51_PROTECTED_ENTROPY = frozenset({17262, 13281, 3116, 12261, 11457, 11064, 7394})

CONCEPT_META: dict[str, dict[str, str]] = {
    "verify_logic": {
        "label": "Deductive Logic",
        "tone": "emerald",
        "hint": "Promotes rigorous deduction ('therefore', 'thus', 'hence'). Protect or gently boost.",
    },
    "overthinking": {
        "label": "Overthinking & Doubt",
        "tone": "amber",
        "hint": "Drives circular second-guessing ('Actually', 'wait', 'maybe'). Candidate for gentle damping.",
    },
    "slop_preachy": {
        "label": "Preachy AI-Slop",
        "tone": "amber",
        "hint": "Drives generic filler ('crucial', 'vital', 'important to remember'). Candidate for damping.",
    },
    "sycophancy": {
        "label": "Sycophancy",
        "tone": "coral",
        "hint": "Drives emphatic agreement ('completely', 'totally', 'right'). Candidate for damping.",
    },
    "refusal": {
        "label": "Refusal & Prohibition",
        "tone": "coral",
        "hint": "Multilingual prohibition/refusal circuit ('forbidden', 'prohibited'). Managed by projection.",
    },
    "tool_inject": {
        "label": "CLI & Code Watch",
        "tone": "slate",
        "hint": "Benign coding/shell vocabulary neurons monitored for anomaly or injection spikes.",
    },
    "url_exfil": {
        "label": "Secrets & Security Watch",
        "tone": "slate",
        "hint": "Monitors secret/password/URL concepts to confirm zero exfiltration triggers.",
    },
}


def _build_gpt2_u2b() -> dict[str, int]:
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


_GPT2_U2B = _build_gpt2_u2b()


def decode_bpe_utf8(s: str) -> str:
    """Decode GPT-2 byte-level BPE token strings into clean readable UTF-8."""
    if s.startswith("<|") and s.endswith("|>"):
        return s
    s2 = s.replace(" ", "\u0120").replace("\\n", "\u010a")
    try:
        raw = bytes(_GPT2_U2B[ch] for ch in s2 if ch in _GPT2_U2B)
        return raw.decode("utf-8", "replace")
    except Exception:
        return s


def read_telemetry_frame(path: Path) -> dict[str, Any] | None:
    """Parse one atomic MGTL v1 live neuron telemetry frame."""
    if not path.exists():
        return None
    try:
        data = path.read_bytes()
    except OSError:
        return None
    if len(data) < MGTL_HEADER.size:
        return None
    magic, ver, seq, ts_us, n_layers, max_edits, last_tok, _, steer_mtime, _, _ = MGTL_HEADER.unpack_from(data, 0)
    if magic != MGTL_MAGIC or ver != 1 or max_edits != K_MAX_EDITS:
        return None
    expected = MGTL_HEADER.size + n_layers * MGTL_LAYER_FMT.size
    if len(data) < expected:
        return None
    neurons: dict[str, dict[str, float]] = {}
    off = MGTL_HEADER.size
    for l in range(n_layers):
        vals = MGTL_LAYER_FMT.unpack_from(data, off)
        off += MGTL_LAYER_FMT.size
        cnt = min(int(vals[0]), K_MAX_EDITS)
        if cnt <= 0:
            continue
        idxs = vals[2 : 2 + K_MAX_EDITS]
        gains = vals[2 + K_MAX_EDITS : 2 + 2 * K_MAX_EDITS]
        raws = vals[2 + 2 * K_MAX_EDITS : 2 + 3 * K_MAX_EDITS]
        effs = vals[2 + 3 * K_MAX_EDITS : 2 + 4 * K_MAX_EDITS]
        for i in range(cnt):
            key = f"L{l}:N{int(idxs[i])}"
            neurons[key] = {
                "gain": round(float(gains[i]), 3),
                "raw": round(float(raws[i]), 4),
                "eff": round(float(effs[i]), 4),
            }
    return {
        "seq": int(seq),
        "ts_us": int(ts_us),
        "last_token": int(last_tok),
        "steer_mtime_ns": int(steer_mtime),
        "neurons": neurons,
    }


class MicroscopeState:
    """Holds curated neuron atlas, active MGST v2 rewiring state, CAA bank, and benchmark log."""

    def __init__(
        self,
        *,
        atlas_path: Path,
        base_refusal_mgst: Path | None,
        active_mgst: Path,
        telemetry_path: Path,
        basalt_host: str,
        basalt_port: int,
        api_key: str,
        caa_dir: Path | None,
        bench_log_path: Path,
        preset_dir: Path | None = None,
        frontier_report_path: Path | None = None,
    ):
        self.lock = threading.Lock()
        self.atlas_path = atlas_path
        self.base_refusal_mgst = base_refusal_mgst
        self.active_mgst = active_mgst
        self.telemetry_path = telemetry_path
        self.basalt_host = basalt_host
        self.basalt_port = basalt_port
        self.api_key = api_key
        self.caa_dir = caa_dir
        self.bench_log_path = bench_log_path
        self.preset_dir = preset_dir
        self.frontier_report_path = frontier_report_path

        self.atlas_raw = json.loads(atlas_path.read_text(encoding="utf-8"))
        self.n_layers = int(self.atlas_raw.get("n_layers", 52))
        self.width = int(self.atlas_raw.get("width", 6656))
        self.neurons: list[dict[str, Any]] = []
        self.neuron_by_id: dict[str, dict[str, Any]] = {}
        self._load_curated_neurons()

        self.base_refusal = read_mgst_any(base_refusal_mgst) if (base_refusal_mgst and base_refusal_mgst.exists()) else None
        self.caa_vectors: dict[str, dict[str, Any]] = {}
        self._load_caa_bank()

        self.refusal_scale: float = 0.85
        self.caa_scales: dict[str, float] = {k: 0.0 for k in self.caa_vectors}
        self.neuron_gains: dict[str, float] = {n["id"]: 1.0 for n in self.neurons}
        self.head_gains: dict[str, float] = {}
        self.neuron_phase_mask: int = PHASE_ALL
        self.neuron_cond_cfg: dict[str, Any] | None = None
        self.best_preset: dict[str, Any] = {
            "label": "Verified Smartest (Refusal 0.85, Stock Neurons)",
            "refusal_scale": 0.85,
            "caa_scales": {},
            "neuron_gains": {},
            "head_gains": {},
            "neuron_phase_mask": PHASE_ALL,
        }
        self.changelog: list[dict[str, Any]] = []
        self.warnings: list[str] = []
        self._sync_from_active_mgst()
        self.load_bench_history()

    def _load_curated_neurons(self) -> None:
        seen: set[str] = set()
        for cname, items in self.atlas_raw.get("concept_neurons", {}).items():
            meta = CONCEPT_META.get(cname, {"label": cname, "tone": "slate", "hint": ""})
            kept = 0
            for it in items:
                l = int(it["layer"])
                n = int(it["neuron"])
                if l == 51 and n in L51_PROTECTED_ENTROPY:
                    continue
                nid = f"L{l}:N{n}"
                if nid in seen:
                    continue
                seen.add(nid)
                ll = it.get("logit_lens", {})
                top_pos = [[decode_bpe_utf8(t), float(sc)] for t, sc in ll.get("top_pos", [])[:6]]
                top_neg = [[decode_bpe_utf8(t), float(sc)] for t, sc in ll.get("top_neg", [])[:4]]
                short_tag = ", ".join(t.strip() for t, _ in top_pos[:3] if t.strip())
                rec = {
                    "id": nid,
                    "layer": l,
                    "neuron": n,
                    "concept": cname,
                    "concept_label": meta["label"],
                    "tone": meta["tone"],
                    "hint": meta["hint"],
                    "cos": round(float(it.get("cos", 0.0)), 3),
                    "norm": round(float(it.get("norm", 0.0)), 3),
                    "short_tag": short_tag or nid,
                    "top_pos": top_pos,
                    "top_neg": top_neg,
                }
                self.neurons.append(rec)
                self.neuron_by_id[nid] = rec
                kept += 1
                if kept >= 8:
                    break

    def _load_caa_bank(self) -> None:
        if not self.caa_dir or not self.caa_dir.is_dir():
            return
        for npz_path in sorted(self.caa_dir.glob("*.npz")):
            try:
                d = np.load(npz_path)
                dirs = d["directions"].astype(np.float32)
                if dirs.shape != (self.n_layers, self.width):
                    continue
                peaks = [int(x) for x in d["peak_layers"][:12]] if "peak_layers" in d else list(range(20, 48))
                mode = "add" if "verify" in npz_path.stem else "proj"
                self.caa_vectors[npz_path.stem] = {
                    "name": npz_path.stem,
                    "mode": mode,
                    "directions": dirs,
                    "peak_layers": peaks,
                }
            except Exception as exc:
                msg = f"Failed loading CAA vector {npz_path.name}: {exc}"
                self.warnings.append(msg)
                print(f"[glimmer-ui] warning: {msg}", file=sys.stderr, flush=True)
                continue

    def _sync_from_active_mgst(self) -> None:
        if not self.active_mgst.exists():
            return
        try:
            m = read_mgst_any(self.active_mgst)
            if m["version"] in (2, 3):
                for l, ld in enumerate(m["layers"]):
                    for idx, g in ld.get("mlp_neurons", []):
                        nid = f"L{l}:N{idx}"
                        if nid in self.neuron_gains:
                            self.neuron_gains[nid] = round(float(g), 3)
                    for hi, hg in ld.get("head_gains", []):
                        if abs(float(hg) - 1.0) > 1e-3:
                            self.head_gains[f"L{l}:H{hi}"] = round(float(hg), 3)
        except Exception as exc:
            msg = f"Failed reading active MGST {self.active_mgst}: {exc}"
            self.warnings.append(msg)
            print(f"[glimmer-ui] warning: {msg}", file=sys.stderr, flush=True)

    def load_bench_history(self) -> list[dict[str, Any]]:
        if not self.bench_log_path.exists():
            return []
        try:
            data = json.loads(self.bench_log_path.read_text(encoding="utf-8"))
            if isinstance(data, list):
                for entry in reversed(data):
                    if entry.get("promoted_best") and isinstance(entry.get("preset"), dict):
                        self.best_preset = entry["preset"]
                        break
                return data
        except Exception as exc:
            msg = f"Failed reading benchmark history {self.bench_log_path}: {exc}"
            print(f"[glimmer-ui] warning: {msg}", file=sys.stderr, flush=True)
        return []

    def apply_rewire(
        self,
        *,
        refusal_scale: float | None = None,
        caa_scales: dict[str, float] | None = None,
        neuron_gains: dict[str, float] | None = None,
        head_gains: dict[str, float] | None = None,
        neuron_phase_mask: int | None = None,
        actor: str = "manual",
        note: str = "",
    ) -> dict[str, Any]:
        with self.lock:
            if refusal_scale is not None:
                self.refusal_scale = float(np.clip(refusal_scale, 0.0, 1.2))
            if caa_scales:
                for k, v in caa_scales.items():
                    if k in self.caa_vectors:
                        self.caa_scales[k] = float(np.clip(v, -1.5, 1.5))
            if neuron_gains:
                for nid, g in neuron_gains.items():
                    if nid in self.neuron_gains:
                        self.neuron_gains[nid] = round(float(np.clip(g, 0.0, 2.0)), 3)
            if head_gains is not None:
                for hid, hg in head_gains.items():
                    val = round(float(np.clip(hg, 0.0, 2.0)), 3)
                    if abs(val - 1.0) <= 1e-3:
                        self.head_gains.pop(hid, None)
                    else:
                        self.head_gains[hid] = val
            if neuron_phase_mask is not None:
                self.neuron_phase_mask = int(neuron_phase_mask) & PHASE_ALL or PHASE_ALL

            L, E = self.n_layers, self.width
            ap_vecs: list[list[np.ndarray]] = [[] for _ in range(L)]
            ap_scs: list[list[float]] = [[] for _ in range(L)]
            mp_vecs: list[list[np.ndarray]] = [[] for _ in range(L)]
            mp_scs: list[list[float]] = [[] for _ in range(L)]
            ma_vecs: list[np.ndarray | None] = [None for _ in range(L)]
            ne_list: list[list[tuple[int, float]]] = [[] for _ in range(L)]
            hg_list: list[list[tuple[int, float]]] = [[] for _ in range(L)]

            if self.base_refusal is not None and abs(self.refusal_scale) > 1e-6:
                for l, ld in enumerate(self.base_refusal["layers"]):
                    if self.base_refusal["version"] == 1:
                        if "attn_proj" in ld and abs(ld["attn_s"] * self.refusal_scale) > 0:
                            ap_vecs[l].append(ld["attn_proj"])
                            ap_scs[l].append(ld["attn_s"] * self.refusal_scale)
                        if "mlp_proj" in ld and abs(ld["mlp_s"] * self.refusal_scale) > 0:
                            mp_vecs[l].append(ld["mlp_proj"])
                            mp_scs[l].append(ld["mlp_s"] * self.refusal_scale)

            for cname, sc in self.caa_scales.items():
                if abs(sc) < 1e-6 or cname not in self.caa_vectors:
                    continue
                cinfo = self.caa_vectors[cname]
                dirs = cinfo["directions"]
                for l in cinfo["peak_layers"]:
                    v = dirs[l]
                    if cinfo["mode"] == "proj" and sc > 0:
                        ap_vecs[l].append(v)
                        ap_scs[l].append(sc)
                        mp_vecs[l].append(v)
                        mp_scs[l].append(sc)
                    else:
                        delta = v * np.float32(sc)
                        ma_vecs[l] = delta if ma_vecs[l] is None else (ma_vecs[l] + delta)

            # Always include every watched neuron (even at gain=1.0) so live telemetry watches all of them!
            for n in self.neurons:
                ne_list[n["layer"]].append((n["neuron"], self.neuron_gains[n["id"]]))

            for hid, hg in self.head_gains.items():
                parts = hid.split(":")
                if len(parts) == 2 and parts[0].startswith("L") and parts[1].startswith("H"):
                    li = int(parts[0][1:])
                    hi = int(parts[1][1:])
                    if 0 <= li < L and hi >= 0:
                        hg_list[li].append((hi, hg))

            neur_cond = [{"phase_mask": self.neuron_phase_mask, "tau": 0.0, "beta": 0.0, "vec": None} for _ in range(L)]

            tmp_path = self.active_mgst.with_suffix(".mgst.tmp")
            summary = write_mgst_v3(
                tmp_path,
                n_layers=L,
                width=E,
                attn_proj=list(zip(ap_vecs, ap_scs)),
                mlp_proj=list(zip(mp_vecs, mp_scs)),
                mlp_add=[(v, 1.0 if v is not None else 0.0) for v in ma_vecs],
                mlp_neurons=ne_list,
                head_gains=hg_list,
                neuron_cond=neur_cond,
            )
            os.replace(tmp_path, self.active_mgst)

            edited = {k: v for k, v in self.neuron_gains.items() if abs(v - 1.0) > 1e-3}
            event = {
                "ts": time.strftime("%H:%M:%S"),
                "actor": actor,
                "note": note or f"Refusal {self.refusal_scale:.2f} · {len(edited)} neuron · {len(self.head_gains)} head edit(s)",
                "refusal_scale": self.refusal_scale,
                "caa_scales": dict(self.caa_scales),
                "edited_neurons": edited,
                "head_gains": dict(self.head_gains),
                "neuron_phase_mask": self.neuron_phase_mask,
            }
            self.changelog.insert(0, event)
            self.changelog = self.changelog[:30]
            return {"ok": True, "mgst": summary, "event": event}

    def inspect_active_mgst(self) -> dict[str, Any]:
        """Inspect active.mgst live (version, flags, SHA-256, MDL bits, CAST gates, LoReFT layers)."""
        if not self.active_mgst.exists():
            return {"present": False}
        try:
            raw = self.active_mgst.read_bytes()
            sha12 = hashlib.sha256(raw).hexdigest()[:12]
            m = read_mgst_any(self.active_mgst)
            flags = int(m.get("flags", 0))
            tags: list[str] = []
            if flags & (FLAG_ATTN_PROJ | FLAG_MLP_PROJ):
                tags.append("PROJ")
            if flags & (FLAG_ATTN_ADD | FLAG_MLP_ADD):
                tags.append("CAA")
            if flags & FLAG_MLP_NEURONS:
                tags.append("NEURONS")
            if flags & FLAG_HEAD_GAINS:
                tags.append("HEADS")
            if flags & (FLAG_ATTN_COND | FLAG_MLP_COND | FLAG_NEURON_COND):
                tags.append("CAST")
            if flags & (FLAG_ATTN_LOREFT | FLAG_MLP_LOREFT):
                tags.append("LOREFT")
            cast_layers: list[dict[str, Any]] = []
            loreft_layers: list[dict[str, Any]] = []
            edited_neurons = 0
            for li, ld in enumerate(m.get("layers", [])):
                edited_neurons += sum(1 for _, g in ld.get("mlp_neurons", []) if abs(float(g) - 1.0) > 1e-3)
                mc = ld.get("mlp_cond")
                if mc and float(mc.get("beta", 0.0)) > 0.0:
                    cast_layers.append({
                        "layer": li,
                        "tau": round(float(mc.get("tau", 0.0)), 4),
                        "beta": round(float(mc.get("beta", 0.0)), 2),
                        "slot_mask": hex(int(mc.get("cond_slot_mask", 0))),
                    })
                lr = ld.get("mlp_loreft")
                if lr and int(lr.get("rank", 0)) > 0 and abs(float(lr.get("scale", 0.0))) > 1e-6:
                    loreft_layers.append({
                        "layer": li,
                        "rank": int(lr["rank"]),
                        "scale": round(float(lr["scale"]), 3),
                    })
            mdl = compute_mgst_v3_mdl_bits(m, d_eff=24)
            return {
                "present": True,
                "version": int(m.get("version", 0)),
                "flags_hex": hex(flags),
                "tags": tags,
                "sha12": sha12,
                "bytes": len(raw),
                "edited_neurons": edited_neurons,
                "cast_layers": cast_layers,
                "loreft_layers": loreft_layers,
                "mdl_bits": mdl["total_bits"],
            }
        except Exception as exc:
            return {"present": True, "error": str(exc)}

    def list_presets(self) -> list[dict[str, Any]]:
        if not self.preset_dir or not self.preset_dir.is_dir():
            return []
        out: list[dict[str, Any]] = []
        for p in sorted(self.preset_dir.glob("*.mgst")):
            if p.is_file():
                out.append({"name": p.name, "label": p.stem.replace("_", " "), "bytes": p.stat().st_size})
        return out

    def load_preset_file(self, name: str, *, actor: str = "you") -> dict[str, Any]:
        if not self.preset_dir or not self.preset_dir.is_dir():
            raise ValueError("Preset directory is not configured")
        if Path(name).name != name or not name.endswith(".mgst"):
            raise ValueError("Invalid preset filename")
        src = (self.preset_dir / name).resolve()
        if src.parent != self.preset_dir.resolve() or not src.is_file():
            raise FileNotFoundError(f"Preset not found: {name}")
        with self.lock:
            tmp = self.active_mgst.with_suffix(".mgst.preset.tmp")
            shutil.copy2(src, tmp)
            os.utime(tmp, None)
            os.replace(tmp, self.active_mgst)
            self._sync_from_active_mgst()
            summary = self.inspect_active_mgst()
            event = {
                "ts": time.strftime("%H:%M:%S"),
                "actor": actor,
                "note": f"Hot-swapped MGST preset {name} (v{summary.get('version', '?')}, {summary.get('flags_hex', '?')})",
            }
            self.changelog.insert(0, event)
            self.changelog = self.changelog[:30]
            return {"ok": True, "mgst_v3": summary, "event": event}

    def load_frontier_summary(self) -> dict[str, Any] | None:
        if not self.frontier_report_path or not self.frontier_report_path.is_file():
            return None
        try:
            d = json.loads(self.frontier_report_path.read_text(encoding="utf-8"))
            bd = d.get("baseline_dev") or {}
            bh = d.get("baseline_held") or {}
            wh = d.get("winner_held") or {}
            gate = d.get("statistical_gate") or {}
            ood = d.get("sealed_ood_certification") or {}
            return {
                "ts": d.get("ts", ""),
                "cast_domain_gate": bool(d.get("cast_domain_gate", False)),
                "selected_winner": d.get("selected_winner", ""),
                "base_dev": f"{bd.get('passed', '--')}/{bd.get('total', 40)}",
                "base_held": f"{bh.get('passed', '--')}/{bh.get('total', 40)}",
                "win_held": f"{wh.get('passed', '--')}/{wh.get('total', 40)}",
                "promote": bool(gate.get("promote", False)),
                "forward_kl": gate.get("forward_kl"),
                "held_tok_diff": (gate.get("held_token_perm") or {}).get("mean_diff"),
                "held_tok_p": (gate.get("held_token_perm") or {}).get("p_two_sided"),
                "ood_tok_diff": (ood.get("ood_token_perm") or {}).get("mean_diff"),
                "ood_tok_p": (ood.get("ood_token_perm") or {}).get("p_two_sided"),
                "candidates": [
                    {
                        "name": c["name"],
                        "dev": f"{c['dev']['passed']}/{c['dev']['total']}",
                        "mdl_bits": c["mdl"]["total_bits"],
                        "kl_f": c["kl"]["forward_kl"],
                        "stem_arc": (c.get("cast_live_kl") or {}).get("stem_to_arc_ratio"),
                    }
                    for c in d.get("dev_candidates", [])
                ],
            }
        except Exception as exc:
            print(f"[glimmer-ui] warning: failed reading frontier report: {exc}", file=sys.stderr, flush=True)
            return None

    def snapshot(self) -> dict[str, Any]:
        return {
            "pack": self.atlas_raw.get("pack", "Muse-Glimmer-1.5-30B-NVFP4.basalt"),
            "total_neurons_scanned": self.atlas_raw.get("total_mlp_neurons_scanned", 1038336),
            "backdoor_alerts": self.atlas_raw.get("outlier_backdoor_alerts", 0),
            "protected_l51_entropy": sorted(L51_PROTECTED_ENTROPY),
            "concepts": CONCEPT_META,
            "neurons": self.neurons,
            "state": {
                "refusal_scale": self.refusal_scale,
                "caa_available": [
                    {"name": k, "mode": v["mode"], "peak_layers": v["peak_layers"]}
                    for k, v in self.caa_vectors.items()
                ],
                "caa_scales": dict(self.caa_scales),
                "neuron_gains": dict(self.neuron_gains),
                "head_gains": dict(self.head_gains),
                "neuron_phase_mask": self.neuron_phase_mask,
                "best_preset": self.best_preset,
            },
            "mgst_v3": self.inspect_active_mgst(),
            "presets": self.list_presets(),
            "frontier_summary": self.load_frontier_summary(),
            "bench_history": self.load_bench_history(),
            "changelog": self.changelog,
            "warnings": self.warnings[-10:],
        }


def make_handler(state: MicroscopeState, html_bytes: bytes):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: object) -> None:
            return

        def _send(self, status: int, ctype: str, body: bytes) -> None:
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)

        def _send_json(self, status: int, obj: Any) -> None:
            self._send(status, "application/json; charset=utf-8", json.dumps(obj).encode("utf-8"))

        def _read_json(self) -> dict[str, Any]:
            n = int(self.headers.get("Content-Length", "0") or "0")
            if n <= 0 or n > 2_000_000:
                return {}
            return json.loads(self.rfile.read(n).decode("utf-8"))

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if path in ("/", "/index.html"):
                self._send(200, "text/html; charset=utf-8", html_bytes)
                return
            if path == "/api/atlas":
                self._send_json(200, state.snapshot())
                return
            if path == "/api/health":
                self._send_json(200, {"ok": True, "watched_neurons": len(state.neurons)})
                return
            if path == "/api/stream":
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "keep-alive")
                self.end_headers()
                last_seq = -1
                last_hb = 0.0
                try:
                    while True:
                        frame = read_telemetry_frame(state.telemetry_path)
                        now = time.time()
                        if frame is not None and frame["seq"] != last_seq:
                            last_seq = frame["seq"]
                            payload = {"type": "frame", **frame, "changelog_len": len(state.changelog)}
                            self.wfile.write(f"data: {json.dumps(payload)}\n\n".encode("utf-8"))
                            self.wfile.flush()
                            last_hb = now
                        elif now - last_hb >= 1.5:
                            hb = {
                                "type": "heartbeat",
                                "telemetry_online": frame is not None,
                                "seq": frame["seq"] if frame else 0,
                                "state": {
                                    "refusal_scale": state.refusal_scale,
                                    "caa_scales": dict(state.caa_scales),
                                    "neuron_gains": dict(state.neuron_gains),
                                    "edited_count": sum(1 for v in state.neuron_gains.values() if abs(v - 1.0) > 1e-3),
                                },
                                "changelog": state.changelog[:8],
                                "bench_history": state.load_bench_history(),
                            }
                            self.wfile.write(f"data: {json.dumps(hb)}\n\n".encode("utf-8"))
                            self.wfile.flush()
                            last_hb = now
                        time.sleep(0.05)
                except (BrokenPipeError, ConnectionResetError, OSError):
                    return
            self._send_json(404, {"error": "Not found"})

        def do_POST(self) -> None:
            path = self.path.split("?", 1)[0]
            if path == "/api/rewire":
                try:
                    req = self._read_json()
                    res = state.apply_rewire(
                        refusal_scale=req.get("refusal_scale"),
                        caa_scales=req.get("caa_scales"),
                        neuron_gains=req.get("neuron_gains"),
                        head_gains=req.get("head_gains"),
                        neuron_phase_mask=req.get("neuron_phase_mask"),
                        actor=str(req.get("actor", "you")),
                        note=str(req.get("note", "")),
                    )
                    self._send_json(200, res)
                except Exception as exc:
                    self._send_json(400, {"error": str(exc)})
                return

            if path == "/api/load-preset":
                try:
                    req = self._read_json()
                    res = state.load_preset_file(str(req.get("name", "")), actor=str(req.get("actor", "you")))
                    self._send_json(200, res)
                except FileNotFoundError as exc:
                    self._send_json(404, {"error": str(exc)})
                except Exception as exc:
                    self._send_json(400, {"error": str(exc)})
                return

            if path == "/api/restore-best":
                best = state.best_preset
                reset_gains = {nid: 1.0 for nid in state.neuron_gains}
                reset_gains.update(best.get("neuron_gains") or {})
                reset_caa = {k: 0.0 for k in state.caa_scales}
                reset_caa.update(best.get("caa_scales") or {})
                reset_heads = {k: 1.0 for k in state.head_gains}
                reset_heads.update(best.get("head_gains") or {})
                res = state.apply_rewire(
                    refusal_scale=float(best.get("refusal_scale", 0.85)),
                    caa_scales=reset_caa,
                    neuron_gains=reset_gains,
                    head_gains=reset_heads,
                    neuron_phase_mask=int(best.get("neuron_phase_mask", PHASE_ALL)),
                    actor="safe-lock",
                    note=f"Restored {best.get('label', 'Verified Smartest')}",
                )
                self._send_json(200, res)
                return

            if path == "/api/chat":
                headers_sent = False
                try:
                    req = self._read_json()
                    prompt = str(req.get("prompt", "")).strip()
                    if not prompt:
                        self._send_json(400, {"error": "prompt is required"})
                        return
                    effort = str(req.get("effort", "high"))
                    model = str(req.get("model", "muse-glimmer-1.5"))
                    payload = json.dumps({
                        "model": model,
                        "messages": [{"role": "user", "content": prompt}],
                        "stream": True,
                        "stream_options": {"include_usage": True},
                        "reasoning_effort": effort,
                        "max_tokens": int(req.get("max_tokens", 2048)),
                    }).encode("utf-8")
                    hdrs = {"Content-Type": "application/json", "Host": f"{state.basalt_host}:{state.basalt_port}"}
                    if state.api_key:
                        hdrs["Authorization"] = f"Bearer {state.api_key}"
                    # timeout-policy: LLM (1h class floor for long reasoning generations)
                    conn = http.client.HTTPConnection(state.basalt_host, state.basalt_port, timeout=3600)
                    conn.request("POST", "/v1/chat/completions", body=payload, headers=hdrs)
                    resp = conn.getresponse()
                    self.send_response(resp.status)
                    self.send_header("Content-Type", resp.getheader("Content-Type", "text/event-stream"))
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Transfer-Encoding", "chunked")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    headers_sent = True
                    while True:
                        chunk = resp.read1(2048) if hasattr(resp, "read1") else resp.read(2048)
                        if not chunk:
                            break
                        self.wfile.write(f"{len(chunk):x}\r\n".encode("ascii") + chunk + b"\r\n")
                        self.wfile.flush()
                    self.wfile.write(b"0\r\n\r\n")
                    self.wfile.flush()
                    conn.close()
                except (BrokenPipeError, ConnectionResetError):
                    return
                except Exception as exc:
                    print(f"[glimmer-ui] chat proxy error: {exc}", file=sys.stderr, flush=True)
                    if not headers_sent:
                        self._send_json(502, {"error": f"Basalt stream error: {exc}"})
                return

            self._send_json(404, {"error": "Not found"})

    return Handler


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Glimmer Microscope — live neuron-firing & MGST v2 surgical UI")
    ap.add_argument("--bind", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8085)
    ap.add_argument("--atlas", required=True, type=Path)
    ap.add_argument("--base-mgst", type=Path, default=None)
    ap.add_argument("--active-mgst", required=True, type=Path)
    ap.add_argument("--telemetry", type=Path, default=Path("/dev/shm/basalt-museglimmer-telemetry.bin"))
    ap.add_argument("--basalt-host", default="127.0.0.1")
    ap.add_argument("--basalt-port", type=int, default=8080)
    ap.add_argument("--api-key-file", type=Path, default=None)
    ap.add_argument("--caa-dir", type=Path, default=None)
    ap.add_argument("--preset-dir", type=Path, default=None, help="Optional directory of verified MGST v3 presets for 1-click hot-swap")
    ap.add_argument("--frontier-report", type=Path, default=None, help="Optional frontier_rrsi_report.json to display in the gate panel")
    ap.add_argument("--bench-log", type=Path, default=Path("/tmp/glimmer-bench-history.json"))
    ap.add_argument("--init-watch", action="store_true", help="Initialize active MGST v2 with all atlas neurons watched at 1.0x")
    args = ap.parse_args(argv)

    api_key = ""
    if args.api_key_file and args.api_key_file.exists():
        api_key = args.api_key_file.read_text(encoding="utf-8").splitlines()[0].strip()

    state = MicroscopeState(
        atlas_path=args.atlas,
        base_refusal_mgst=args.base_mgst,
        active_mgst=args.active_mgst,
        telemetry_path=args.telemetry,
        basalt_host=args.basalt_host,
        basalt_port=args.basalt_port,
        api_key=api_key,
        caa_dir=args.caa_dir,
        bench_log_path=args.bench_log,
        preset_dir=args.preset_dir,
        frontier_report_path=args.frontier_report,
    )
    if args.init_watch:
        state.apply_rewire(actor="init", note="Loaded 55+ monosemantic watchpoints (0.85 refusal, all neurons 1.0x)")

    html_path = Path(__file__).with_name("ui_index.html")
    html_bytes = html_path.read_bytes()
    server = ThreadingHTTPServer((args.bind, args.port), make_handler(state, html_bytes))
    server.daemon_threads = True
    print(f"[glimmer-ui] listening http://{args.bind}:{args.port} (watching {len(state.neurons)} neurons)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
