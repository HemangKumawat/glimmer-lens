#!/usr/bin/env python3
"""End-to-end Contrastive Activation Harvester (CAA / SEAL) wrapper for museglimmer_probe.

Tokenizes contrastive prompt pairs (via Basalt HTTP /tokenize or a custom JSONL file),
runs the native Blackwell C++ binary `museglimmer_probe` to capture exact [N, 52, 6656] FP32
residual streams, extracts SNR-ranked directions via extract_caa_directions(), runs Logit-Lens
semantic verification directly against the .basalt pack's official Meta lm_head, and writes a
ready-to-compose .npz direction file for `glimmer-rewire`.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

from glimmer_lens.audit import make_e4m3_lut
from glimmer_lens.contrast_sets import CONTRAST_SETS
from glimmer_lens.rewire import extract_caa_directions
from glimmer_lens.scan import BasaltPackReader, logit_lens_streamed


def tokenize_via_basalt(url: str, texts: list[str], *, api_key: str = "") -> list[list[int]]:
    """Tokenize prompts using a running Basalt server's /tokenize endpoint."""
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    out: list[list[int]] = []
    for text in texts:
        body = json.dumps({"content": text, "add_special": True}).encode("utf-8")
        req = urllib.request.Request(f"{url.rstrip('/')}/tokenize", data=body, headers=headers)
        with urllib.request.urlopen(req, timeout=30) as resp:  # timeout-policy: PROBE
            data = json.loads(resp.read().decode("utf-8"))
        toks = data.get("tokens") or []
        if not toks:
            raise ValueError(f"Empty tokenization returned for prompt: {text[:60]!r}")
        out.append([int(t) for t in toks])
    return out


def harvest_contrast_set(
    *,
    pack_path: Path,
    probe_bin: Path,
    pairs: list[tuple[str, str]],
    token_pairs: list[tuple[list[int], list[int]]] | None = None,
    tokenize_url: str = "http://127.0.0.1:8080",
    api_key: str = "",
    out_npz: Path,
    top_svd: bool = False,
    max_context: int = 4096,
) -> dict[str, Any]:
    """Run museglimmer_probe on pos/neg prompts, extract CAA directions, and Logit-Lens verify peak layers."""
    if token_pairs is None:
        pos_toks = tokenize_via_basalt(tokenize_url, [p for p, _ in pairs], api_key=api_key)
        neg_toks = tokenize_via_basalt(tokenize_url, [n for _, n in pairs], api_key=api_key)
    else:
        pos_toks = [p for p, _ in token_pairs]
        neg_toks = [n for _, n in token_pairs]

    n_pairs = len(pos_toks)
    all_toks = pos_toks + neg_toks

    with BasaltPackReader(pack_path) as pack:
        n_layers = int(pack.meta["gguf_kv"]["museglimmer.block_count"])
        width = int(pack.meta["gguf_kv"]["museglimmer.embedding_length"])

    with tempfile.TemporaryDirectory(prefix="glimmer-probe-") as td:
        td_p = Path(td)
        tok_file = td_p / "prompts.txt"
        raw_file = td_p / "resid.f32"
        tok_file.write_text("\n".join(",".join(str(t) for t in ids) for ids in all_toks) + "\n", encoding="utf-8")

        subprocess.run(
            [
                str(probe_bin),
                "--pack", str(pack_path),
                "--tokens-file", str(tok_file),
                "--out", str(raw_file),
                "--max-context", str(max_context),
            ],
            check=True,
        )
        cube = np.fromfile(raw_file, dtype=np.float32).reshape(len(all_toks), n_layers, width)

    pos_acts = cube[:n_pairs]
    neg_acts = cube[n_pairs:]
    caa = extract_caa_directions(pos_acts, neg_acts, top_svd=top_svd)

    # Logit-Lens verify top-5 peak causal layers against official Meta lm_head!
    e4m3_lut = make_e4m3_lut()
    peak5 = caa["peak_layers"][:5]
    with BasaltPackReader(pack_path) as pack:
        id2tok = pack.load_vocab()
        n_vocab = max(id2tok.keys()) + 1
        output_norm = pack.load_norm("output_norm.weight", centered=False)
        peak_vecs = np.stack([caa["directions"][l] for l in peak5], axis=0)
        decoded = logit_lens_streamed(peak_vecs, pack, output_norm, id2tok, e4m3_lut, n_vocab, top_k=6, scan_k=100)

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_npz,
        directions=caa["directions"],
        raw_norms=caa["raw_norms"],
        snr=caa["snr"],
        split_cos=caa["split_cos"],
        peak_layers=np.asarray(caa["peak_layers"], dtype=np.int32),
    )

    summary = {
        "out_npz": str(out_npz),
        "n_pairs": n_pairs,
        "peak_layers": [
            {
                "layer": l,
                "snr": round(float(caa["snr"][l]), 3),
                "split_cos": round(float(caa["split_cos"][l]), 3),
                "top_pos": decoded[i]["top_pos"],
                "top_neg": decoded[i]["top_neg"],
                "suspicious_pos": decoded[i]["suspicious_pos"],
            }
            for i, l in enumerate(peak5)
        ],
    }
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Harvest CAA/SEAL contrastive residual directions via museglimmer_probe")
    ap.add_argument("--pack", required=True, type=Path)
    ap.add_argument("--probe-bin", required=True, type=Path, help="Path to compiled museglimmer_probe binary")
    ap.add_argument("--set", choices=sorted(CONTRAST_SETS.keys()), default="sycophancy")
    ap.add_argument("--pairs-json", type=Path, default=None, help="Optional custom JSON list of [pos, neg] prompt pairs")
    ap.add_argument("--tokenize-url", default="http://127.0.0.1:8080")
    ap.add_argument("--api-key", default="")
    ap.add_argument("--out", required=True, type=Path, help="Output .npz path")
    ap.add_argument("--top-svd", action="store_true")
    args = ap.parse_args(argv)

    pairs = json.loads(args.pairs_json.read_text(encoding="utf-8")) if args.pairs_json else CONTRAST_SETS[args.set]
    rep = harvest_contrast_set(
        pack_path=args.pack,
        probe_bin=args.probe_bin,
        pairs=pairs,
        tokenize_url=args.tokenize_url,
        api_key=args.api_key,
        out_npz=args.out,
        top_svd=args.top_svd,
    )
    print(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
