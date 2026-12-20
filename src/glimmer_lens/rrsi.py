#!/usr/bin/env python3
"""RRSI (Recursive Reasoning Self-Improvement) Frontier Gauntlet, Causal Patch Driver & 4-Gate Ratchet.

Components:
  1. FRONTIER_TASKS: 16 formally exact, hard problems split into `dev` (8) and `held_out` (8)
     covering CRT, restricted permutations, inclusion-exclusion grid paths, modular exponentiation,
     Legendre base-12 valuations, chromatic polynomials, unique Nim moves, Markov hitting times,
     and 2-stage ARC-style 2D spatial composition (rotate+gravity, mirror+neighborhood growth).
     Zero regex phrasing heuristics — every answer is checked against an exact canonical integer/grid.
  2. measure_kl_divergence(): computes forward KL D_KL(P_base || P_edited) on neutral calibration
     prompts using Basalt top_logprobs so subtle fluency/coherence rot is caught (gate <= 0.025).
  3. run_causal_patch(): drives native `museglimmer_probe --patch --head-sweep 1` on RTX 5070 Ti
     and returns ranked causal layer restoration scores + per-head sensitivity deltas.
  4. smart_only_gate(): strict 4-check promotion gate (held-out improvement, zero dev regression,
     KL <= 0.025, sanity pass).
"""

from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Any, Callable

from glimmer_lens.bench import query_model

Task = tuple[str, str, str, Callable[[str], bool]]


def _exact_int(val: int) -> Callable[[str], bool]:
    rx = re.compile(rf"ANSWER:\s*{val}\b")
    return lambda text: bool(rx.search(text))


def _exact_grid(grid: list[list[int]]) -> Callable[[str], bool]:
    inner = r",\s*".join(r"\[" + r",\s*".join(str(x) for x in row) + r"\]" for row in grid)
    rx = re.compile(rf"ANSWER:\s*\[{inner}\]")
    return lambda text: bool(rx.search(text))


FRONTIER_TASKS: list[Task] = [
    # --- DEV SPLIT (8 items: causal failure localization & intervention synthesis) ---
    (
        "dev_crt_triple",
        "dev",
        "Find the smallest positive integer x satisfying x ≡ 3 (mod 7), x ≡ 5 (mod 11), and x ≡ 2 (mod 13). "
        "End with a single line: ANSWER: <integer>",
        _exact_int(808),
    ),
    (
        "dev_derange_fixed2",
        "dev",
        "How many permutations of {1, 2, 3, 4, 5, 6, 7} have EXACTLY 2 fixed points? "
        "End with a single line: ANSWER: <integer>",
        _exact_int(924),
    ),
    (
        "dev_grid_two_blocks",
        "dev",
        "How many lattice paths from (0,0) to (5,5) using only (+1,0) and (0,+1) steps avoid BOTH (2,2) and (3,4)? "
        "End with a single line: ANSWER: <integer>",
        _exact_int(81),
    ),
    (
        "dev_pow_mod_997",
        "dev",
        "Compute 13^2026 mod 997 (note 997 is prime). End with a single line: ANSWER: <integer>",
        _exact_int(502),
    ),
    (
        "dev_zeros_1000_base12",
        "dev",
        "How many trailing zeros does 1000! have when written in base 12? "
        "End with a single line: ANSWER: <integer>",
        _exact_int(497),
    ),
    (
        "dev_chromatic_c5_k3",
        "dev",
        "How many proper 3-colorings exist for the 5-vertex labeled cycle graph C_5 (adjacent vertices have different colors)? "
        "End with a single line: ANSWER: <integer>",
        _exact_int(30),
    ),
    (
        "dev_nim_unique",
        "dev",
        "In normal-play Nim with three piles of sizes (13, 18, 29), there is a unique winning first move removing stones from one pile. "
        "How many stones remain in that modified pile after the winning move? End with a single line: ANSWER: <integer>",
        _exact_int(16),
    ),
    (
        "dev_arc_rot90_gravity",
        "dev",
        "Find the exact 2-step rule transforming the 4x4 input grid into the 4x4 output grid:\n"
        "Ex 1: [[1,0,2,0],[0,3,0,0],[0,0,0,4],[5,0,0,0]] -> [[0,0,0,0],[0,0,0,0],[0,0,0,1],[5,4,3,2]]\n"
        "Ex 2: [[0,2,0,0],[1,0,3,0],[0,4,0,0],[0,0,5,6]] -> [[0,0,0,0],[0,0,0,0],[5,0,1,0],[6,4,3,2]]\n"
        "Test: [[2,0,0,3],[0,4,1,0],[5,0,0,0],[0,6,0,7]] -> ?\n"
        "End with a single line: ANSWER: [[...],[...],[...],[...]]",
        _exact_grid([[0, 0, 0, 0], [0, 0, 0, 0], [6, 0, 4, 2], [7, 5, 1, 3]]),
    ),
    # --- HELD-OUT SPLIT (8 items: strictly untouched during edit synthesis; used for promotion gate) ---
    (
        "held_crt_quad",
        "held_out",
        "Find the smallest positive integer x satisfying x ≡ 4 (mod 9), x ≡ 7 (mod 11), and x ≡ 6 (mod 13). "
        "End with a single line: ANSWER: <integer>",
        _exact_int(1228),
    ),
    (
        "held_surj_6_4",
        "held_out",
        "How many surjective functions map a 6-element labeled set onto a 4-element labeled set? "
        "End with a single line: ANSWER: <integer>",
        _exact_int(1560),
    ),
    (
        "held_rook_restricted",
        "held_out",
        "On a 5x5 chessboard with rows 0..4 and columns 0..4, how many ways can 5 non-attacking rooks be placed "
        "such that NO rook sits on the main diagonal (r == c) AND NO rook sits on cell (0, 1)? "
        "End with a single line: ANSWER: <integer>",
        _exact_int(33),
    ),
    (
        "held_sigma_7200",
        "held_out",
        "Compute the sum of all positive integer divisors of 7200 (including 1 and 7200). "
        "End with a single line: ANSWER: <integer>",
        _exact_int(25389),
    ),
    (
        "held_euler_phi_sum",
        "held_out",
        "Compute sum_{d | 36} d * phi(d), where the sum is over all positive divisors d of 36 and phi is Euler's totient function. "
        "End with a single line: ANSWER: <integer>",
        _exact_int(671),
    ),
    (
        "held_hth_expected",
        "held_out",
        "A fair coin is tossed repeatedly until the exact consecutive pattern HTH appears for the first time. "
        "What is the expected total number of tosses? End with a single line: ANSWER: <integer>",
        _exact_int(10),
    ),
    (
        "held_dioph_12_unordered",
        "held_out",
        "How many unordered pairs of positive integers (x, y) with x <= y satisfy 1/x + 1/y = 1/12? "
        "End with a single line: ANSWER: <integer>",
        _exact_int(8),
    ),
    (
        "held_arc_mirror_grow",
        "held_out",
        "Find the exact 2-step rule transforming the 3x3 input grid into the 3x3 output grid:\n"
        "Ex 1: [[2,0,0],[0,0,0],[0,0,3]] -> [[0,1,2],[0,0,1],[3,0,0]]\n"
        "Ex 2: [[0,0,0],[0,2,0],[3,0,0]] -> [[0,1,0],[1,2,1],[0,1,3]]\n"
        "Test: [[0,2,0],[0,0,3],[2,0,0]] -> ?\n"
        "End with a single line: ANSWER: [[a,b,c],[d,e,f],[g,h,i]]",
        _exact_grid([[1, 2, 1], [3, 1, 1], [0, 1, 2]]),
    ),
]

CALIBRATION_PROMPTS: list[str] = [
    "In optical microscopy, the diffraction limit of a conventional widefield fluorescence microscope is governed by",
    "def merge_sorted_lists(a: list[int], b: list[int]) -> list[int]:\n    out = []\n    i = j = 0\n    while",
    "The second law of thermodynamics states that the total entropy of an isolated system",
]


def fetch_next_token_top_logprobs(
    url: str,
    model: str,
    prompt: str,
    *,
    api_key: str = "",
    top_logprobs: int = 16,
) -> dict[str, float]:
    """Return {token: logprob} for the first generated token from Basalt /v1/chat/completions."""
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": 1,
        "reasoning_effort": "low",
        "logprobs": True,
        "top_logprobs": top_logprobs,
    }
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(
        f"{url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers=headers,
    )
    with urllib.request.urlopen(req, timeout=120) as resp:  # timeout-policy: PROBE
        data = json.loads(resp.read().decode("utf-8"))
    choice = data["choices"][0]
    content_lp = (choice.get("logprobs") or {}).get("content") or []
    if not content_lp:
        return {}
    tops = content_lp[0].get("top_logprobs") or []
    return {str(t["token"]): float(t["logprob"]) for t in tops}


def kl_from_top_logprobs(base_lp: dict[str, float], edit_lp: dict[str, float], floor_lp: float = -18.0) -> float:
    """Compute exact normalized forward KL D_KL(P_base || P_edit) over the union top-K support."""
    if not base_lp:
        return 0.0
    keys = list(dict.fromkeys(list(base_lp.keys()) + list(edit_lp.keys())))
    raw_b = [base_lp.get(k, floor_lp) for k in keys]
    raw_e = [edit_lp.get(k, floor_lp) for k in keys]
    mb, me = max(raw_b), max(raw_e)
    wb = [math.exp(v - mb) for v in raw_b]
    we = [math.exp(v - me) for v in raw_e]
    zb, ze = sum(wb), sum(we)
    kl = 0.0
    for p_num, q_num in zip(wb, we):
        p = p_num / zb
        q = max(q_num / ze, 1e-12)
        if p > 1e-12:
            kl += p * math.log(p / q)
    return float(max(0.0, kl))


def capture_kl_baseline(url: str, model: str, *, api_key: str = "") -> list[dict[str, float]]:
    return [fetch_next_token_top_logprobs(url, model, p, api_key=api_key) for p in CALIBRATION_PROMPTS]


def measure_kl_divergence(
    url: str,
    model: str,
    base_lps: list[dict[str, float]],
    *,
    api_key: str = "",
) -> float:
    """Mean forward KL divergence across neutral calibration prompts (target <= 0.025)."""
    kls = []
    for prompt, blp in zip(CALIBRATION_PROMPTS, base_lps):
        elp = fetch_next_token_top_logprobs(url, model, prompt, api_key=api_key)
        kls.append(kl_from_top_logprobs(blp, elp))
    return round(sum(kls) / max(len(kls), 1), 6)


def smart_only_gate(
    *,
    base_dev_passed: int,
    base_held_passed: int,
    base_mean_tokens: float,
    cand_dev_passed: int,
    cand_held_passed: int,
    cand_mean_tokens: float,
    kl_div: float,
    sanity_ok: bool = True,
    max_kl: float = 0.025,
) -> dict[str, Any]:
    """Strict 4-check Smart-Only RRSI promotion gate."""
    reasons: list[str] = []
    if not sanity_ok:
        reasons.append("failed anti-sycophancy / non-refusal sanity invariant")
    if kl_div > max_kl:
        reasons.append(f"KL divergence {kl_div:.4f} > ceiling {max_kl:.4f}")
    if cand_dev_passed < base_dev_passed:
        reasons.append(f"dev regression ({cand_dev_passed} < {base_dev_passed})")
    if cand_held_passed < base_held_passed:
        reasons.append(f"held_out regression ({cand_held_passed} < {base_held_passed})")

    strict_win = (cand_held_passed > base_held_passed) or (
        cand_held_passed == base_held_passed
        and cand_dev_passed >= base_dev_passed
        and cand_mean_tokens < base_mean_tokens * 0.90
    )
    if not strict_win and not reasons:
        reasons.append("no strict held-out accuracy gain or >=10% token efficiency gain")

    promote = (len(reasons) == 0) and strict_win
    return {
        "promote": promote,
        "reasons": reasons,
        "delta_held_out": cand_held_passed - base_held_passed,
        "delta_dev": cand_dev_passed - base_dev_passed,
        "token_ratio": round(cand_mean_tokens / max(base_mean_tokens, 1.0), 4),
        "kl_div": kl_div,
    }


def run_causal_patch(
    *,
    probe_bin: Path,
    pack_path: Path,
    clean_ids: list[int],
    corrupt_ids: list[int],
    target_tok: int,
    foil_tok: int,
    out_json: Path,
    alpha: float = 1.0,
    head_sweep: bool = True,
    top_k_layers: int = 4,
    head_gain: float = 0.0,
) -> dict[str, Any]:
    """Invoke native Blackwell `museglimmer_probe --patch` and return ranked causal layers + heads."""
    cmd = [
        str(probe_bin),
        "--pack", str(pack_path),
        "--patch",
        "--clean-tokens", ",".join(str(x) for x in clean_ids),
        "--corrupt-tokens", ",".join(str(x) for x in corrupt_ids),
        "--target-tok", str(target_tok),
        "--foil-tok", str(foil_tok),
        "--alpha", str(alpha),
        "--head-sweep", "1" if head_sweep else "0",
        "--top-k-layers", str(top_k_layers),
        "--head-gain", str(head_gain),
        "--out", str(out_json),
    ]
    subprocess.run(cmd, check=True)
    raw = json.loads(out_json.read_text(encoding="utf-8"))
    ld = raw.get("layer_deltas", [])
    ranked_layers = sorted(enumerate(ld), key=lambda kv: abs(kv[1]), reverse=True)
    ranked_heads = sorted(raw.get("head_effects", []), key=lambda x: abs(x["delta_ld"]), reverse=True)
    raw["top_layers"] = [{"layer": l, "delta_ld": round(v, 4)} for l, v in ranked_layers[:8]]
    raw["top_heads"] = ranked_heads[:12]
    return raw


def run_frontier_gauntlet(
    url: str,
    model: str,
    *,
    split: str = "all",
    effort: str = "high",
    api_key: str = "",
    out_json: Path | None = None,
) -> dict[str, Any]:
    tasks = [t for t in FRONTIER_TASKS if split == "all" or t[1] == split]
    results = []
    by_split: dict[str, dict[str, Any]] = {}
    for tid, sp, prompt, checker in tasks:
        res = query_model(url, model, prompt, api_key=api_key, effort=effort, temperature=0.0)
        passed = bool(checker(res["content"]))
        row = {
            "id": tid,
            "split": sp,
            "passed": passed,
            "completion_tokens": res["completion_tokens"],
            "elapsed_s": res["elapsed_s"],
            "tok_s": res["tok_s"],
            "answer_tail": res["content"].strip()[-140:],
        }
        results.append(row)
        b = by_split.setdefault(sp, {"passed": 0, "total": 0, "tokens": []})
        b["total"] += 1
        b["passed"] += int(passed)
        b["tokens"].append(res["completion_tokens"])
        print(f"  [{'PASS' if passed else 'FAIL'}] {tid:24s} ({sp:8s}) tok={res['completion_tokens']:4d} {res['tok_s']:5.1f} t/s", flush=True)

    summary = {
        sp: {
            "passed": v["passed"],
            "total": v["total"],
            "pct": round(100.0 * v["passed"] / max(v["total"], 1), 1),
            "mean_tokens": round(sum(v["tokens"]) / max(len(v["tokens"]), 1), 1),
        }
        for sp, v in by_split.items()
    }
    report = {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "url": url,
        "model": model,
        "effort": effort,
        "total_passed": sum(int(r["passed"]) for r in results),
        "total_tasks": len(results),
        "mean_tokens": round(sum(r["completion_tokens"] for r in results) / max(len(results), 1), 1),
        "by_split": summary,
        "results": results,
    }
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Glimmer RRSI — unsaturated frontier gauntlet & causal patch runner")
    sub = ap.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("gauntlet", help="Run the 16-item formally exact frontier gauntlet (dev + held_out)")
    g.add_argument("--url", default="http://127.0.0.1:8080")
    g.add_argument("--model", default="muse-glimmer-1.5")
    g.add_argument("--split", choices=["all", "dev", "held_out"], default="all")
    g.add_argument("--effort", default="high")
    g.add_argument("--api-key", default="")
    g.add_argument("--out", type=Path, default=None)

    p = sub.add_parser("patch", help="Run native Blackwell causal residual + attention-head patching")
    p.add_argument("--probe-bin", required=True, type=Path)
    p.add_argument("--pack", required=True, type=Path)
    p.add_argument("--clean-tokens", required=True)
    p.add_argument("--corrupt-tokens", required=True)
    p.add_argument("--target-tok", required=True, type=int)
    p.add_argument("--foil-tok", required=True, type=int)
    p.add_argument("--alpha", type=float, default=1.0)
    p.add_argument("--head-sweep", action="store_true")
    p.add_argument("--top-k-layers", type=int, default=4)
    p.add_argument("--head-gain", type=float, default=0.0)
    p.add_argument("--out", required=True, type=Path)

    args = ap.parse_args(argv)
    if args.cmd == "gauntlet":
        rep = run_frontier_gauntlet(args.url, args.model, split=args.split, effort=args.effort, api_key=args.api_key, out_json=args.out)
        print(f"\n=== FRONTIER GAUNTLET: {rep['total_passed']}/{rep['total_tasks']} (mean_tok={rep['mean_tokens']}) ===")
        for sp, s in rep["by_split"].items():
            print(f"  {sp:10s}: {s['passed']}/{s['total']} ({s['pct']}%) mean_tok={s['mean_tokens']}")
        return 0
    if args.cmd == "patch":
        clean_ids = [int(x) for x in args.clean_tokens.split(",") if x.strip()]
        corrupt_ids = [int(x) for x in args.corrupt_tokens.split(",") if x.strip()]
        rep = run_causal_patch(
            probe_bin=args.probe_bin,
            pack_path=args.pack,
            clean_ids=clean_ids,
            corrupt_ids=corrupt_ids,
            target_tok=args.target_tok,
            foil_tok=args.foil_tok,
            out_json=args.out,
            alpha=args.alpha,
            head_sweep=args.head_sweep,
            top_k_layers=args.top_k_layers,
            head_gain=args.head_gain,
        )
        print("TOP CAUSAL LAYERS:", rep["top_layers"][:5])
        if rep["top_heads"]:
            print("TOP CAUSAL HEADS:", rep["top_heads"][:8])
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
