#!/usr/bin/env python3
"""Executable Program-Synthesis Test-Time MDL for 3-Stage ARC-AGI-2 (arXiv:2509.22445).

Replaces prose CoT grid simulation (which spins into thinking-budget ceilings on 3-stage
2D transforms) with:
  1. Generating K candidate pure-Python `def transform(grid)` programs.
  2. Executing each candidate safely inside an AST-allowlisted, isolated subprocess (`python -I -S`)
     against ALL training `(input, output)` examples to measure exact `train_residual_bits`.
  3. Selecting the test prediction via DeepMind MDL:
         MDL(p) = sum_i grid_residual_bits(p(x_i), y_i) + alpha_code * L_code(p)
     comparing `pass@1`, `majority_vote`, `mdl_rank`, and `oracle pass@K` head-to-head.
"""
from __future__ import annotations

import argparse
import ast
import concurrent.futures
import json
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from glimmer_lens.bench import query_model
from glimmer_lens.frontier_100 import (
    FrontierItem,
    build_frontier_100,
    grid_residual_bits,
    rank_candidates_mdl,
)

_PY_FENCE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_EXAMPLE_RE = re.compile(r"^Example\s+\d+:\s*(\[\[.*?\]\])\s*->\s*(\[\[.*?\]\])\s*$", re.MULTILINE)
_TEST_RE = re.compile(r"^Test:\s*(\[\[.*?\]\])\s*->\s*\?\s*$", re.MULTILINE)

_FORBIDDEN_CALLS: frozenset[str] = frozenset({
    "__import__", "breakpoint", "compile", "delattr", "dir", "eval", "exec",
    "getattr", "globals", "hasattr", "input", "locals", "memoryview", "open",
    "setattr", "type", "vars",
})


def parse_arc_prompt(prompt: str) -> tuple[list[tuple[list[list[int]], list[list[int]]]], list[list[int]]]:
    """Parse training `(input, output)` pairs and `test_in` from a frontier_100 ARC prompt."""
    examples: list[tuple[list[list[int]], list[list[int]]]] = []
    for m in _EXAMPLE_RE.finditer(prompt):
        inp = json.loads(m.group(1))
        out = json.loads(m.group(2))
        examples.append((inp, out))
    mt = _TEST_RE.search(prompt)
    if not examples or mt is None:
        raise ValueError("Could not parse ARC training pairs and test grid from prompt")
    test_in = json.loads(mt.group(1))
    return examples, test_in


def _color_hist(g: list[list[int]]) -> dict[int, int]:
    h: dict[int, int] = {}
    for row in g:
        for v in row:
            h[v] = h.get(v, 0) + 1
    return dict(sorted(h.items()))


def _orientations(g: list[list[int]]) -> dict[str, list[list[int]]]:
    h, w = len(g), len(g[0])
    return {
        "identity": [row[:] for row in g],
        "rot90_cw": [[g[h - 1 - r][c] for r in range(h)] for c in range(w)],
        "rot90_ccw": [[g[r][w - 1 - c] for r in range(h)] for c in range(w)],
        "flip_h": [list(reversed(row)) for row in g],
        "flip_v": [row[:] for row in reversed(g)],
        "transpose": [list(col) for col in zip(*g)],
    }


def extract_arc_perception_summary(
    train_pairs: list[tuple[list[list[int]], list[list[int]]]],
) -> str:
    """Deterministic zero-leakage structural summary computed strictly from training pairs."""
    lines: list[str] = ["Deterministic training-pair structural observations:"]
    orient_scores: dict[str, list[float]] = {}
    for idx, (inp, out) in enumerate(train_pairs, 1):
        ih, iw = len(inp), len(inp[0])
        oh, ow = len(out), len(out[0])
        ci, co = _color_hist(inp), _color_hist(out)
        added = sorted(set(co) - set(ci))
        removed = sorted(set(ci) - set(co))
        nz_same = sum(v for k, v in ci.items() if k != 0) == sum(v for k, v in co.items() if k != 0)
        lines.append(
            f"  Ex {idx}: shape {ih}x{iw}->{oh}x{ow}, colors {ci}->{co}"
            + (f", added={added}" if added else "")
            + (f", removed={removed}" if removed else "")
            + (", nonzero_count_preserved" if nz_same else ", nonzero_count_changed")
        )
        for name, og in _orientations(inp).items():
            if len(og) == oh and len(og[0]) == ow:
                match = sum(
                    1 for r in range(oh) for c in range(ow) if og[r][c] == out[r][c]
                ) / float(oh * ow)
                orient_scores.setdefault(name, []).append(match)
    if orient_scores:
        ranked = sorted(
            ((sum(v) / len(v), k) for k, v in orient_scores.items() if len(v) == len(train_pairs)),
            reverse=True,
        )
        top_str = ", ".join(f"{k}={100.0 * sc:.0f}%" for sc, k in ranked[:3])
        lines.append(f"  Mean cell overlap with base orientations: {top_str}")
    return "\n".join(lines)


def build_program_synthesis_prompt(
    train_pairs: list[tuple[list[list[int]], list[list[int]]]],
    test_in: list[list[int]],
    *,
    feedback: str = "",
    include_perception: bool = True,
) -> str:
    """Build a crisp pure-Python program synthesis prompt strictly from training examples."""
    lines = [
        "Deduce the exact multi-step 2D grid transformation rule from the training examples below.",
        "Write a concise, pure-Python function `def transform(grid):` that takes a 2D list of ints",
        "`grid` (without mutating the input) and returns the transformed 2D list of ints.",
        "Rules: use ONLY Python built-ins (no imports). Keep reasoning brief and return ONE ```python ... ``` code block.",
        "",
    ]
    for i, (inp, out) in enumerate(train_pairs, 1):
        lines.append(f"Example {i}:")
        lines.append(f"  input  = {json.dumps(inp, separators=(',', ':'))}")
        lines.append(f"  output = {json.dumps(out, separators=(',', ':'))}")
    if include_perception:
        lines.append("")
        lines.append(extract_arc_perception_summary(train_pairs))
    lines.append(f"\nTest input shape: {len(test_in)}x{len(test_in[0])} (your function must generalize, not hardcode).")
    if feedback:
        lines.append("\nPrevious candidate failed training check:")
        lines.append(feedback)
        lines.append("Fix the rule so `transform` matches ALL training examples exactly.")
    lines.append("\nEmit a single ```python block defining `def transform(grid):`.")
    return "\n".join(lines)


def extract_python_code(text: str) -> str:
    """Extract the final fenced Python code block (or fallback `def transform` slice)."""
    blocks = _PY_FENCE_RE.findall(text or "")
    if blocks:
        # Prefer the last block that actually defines `def transform`
        for blk in reversed(blocks):
            if "def transform" in blk:
                return blk.strip()
        return blocks[-1].strip()
    m = re.search(r"(def\s+transform\s*\(.*)", text or "", re.DOTALL)
    return m.group(1).strip() if m else ""


def validate_arc_ast(code: str) -> tuple[bool, str]:
    """Static AST safety gate: pure-Python grid logic only; no imports, dunders, or dangerous builtins."""
    if not code or len(code) > 12_000:
        return False, "empty_or_too_long"
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return False, f"syntax_error:{exc.msg}"
    has_transform = False
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            return False, "forbidden_import"
        if isinstance(node, ast.FunctionDef) and node.name == "transform":
            has_transform = True
        if isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            return False, f"forbidden_dunder_attr:{node.attr}"
        if isinstance(node, ast.Name) and (node.id.startswith("__") or node.id in _FORBIDDEN_CALLS):
            return False, f"forbidden_name:{node.id}"
    if not has_transform:
        return False, "missing_def_transform"
    return True, "ok"


_SANDBOX_RUNNER = r"""
import copy, json, resource, sys
try:
    resource.setrlimit(resource.RLIMIT_CPU, (2, 2))
    resource.setrlimit(resource.RLIMIT_AS, (512 * 1024 * 1024, 512 * 1024 * 1024))
except Exception:
    pass
payload = json.loads(sys.stdin.read())
code = payload["code"]
train_in = payload["train_in"]
test_in = payload["test_in"]
safe_builtins = {
    "abs": abs, "all": all, "any": any, "bool": bool, "dict": dict,
    "enumerate": enumerate, "filter": filter, "float": float, "frozenset": frozenset,
    "int": int, "isinstance": isinstance, "len": len, "list": list, "map": map,
    "max": max, "min": min, "pow": pow, "range": range, "reversed": reversed,
    "round": round, "set": set, "sorted": sorted, "str": str, "sum": sum,
    "tuple": tuple, "zip": zip, "ValueError": ValueError, "IndexError": IndexError,
}
ns = {"__builtins__": safe_builtins}
exec(code, ns, ns)
fn = ns["transform"]
def _check_grid(g):
    if not isinstance(g, list) or not g or len(g) > 64:
        return None
    w = None
    out = []
    for row in g:
        if not isinstance(row, list) or not row or len(row) > 64:
            return None
        if w is None:
            w = len(row)
        elif len(row) != w:
            return None
        r_ints = []
        for v in row:
            if isinstance(v, bool) or not isinstance(v, int):
                return None
            r_ints.append(int(v))
        out.append(r_ints)
    return out
train_preds = [_check_grid(fn(copy.deepcopy(g))) for g in train_in]
test_pred = _check_grid(fn(copy.deepcopy(test_in)))
sys.stdout.write(json.dumps({"ok": True, "train_preds": train_preds, "test_pred": test_pred}))
"""


def safe_exec_arc_program(
    code: str,
    train_pairs: list[tuple[list[list[int]], list[list[int]]]],
    test_in: list[list[int]],
    *,
    timeout_s: float = 3.0,
) -> dict[str, Any]:
    """Execute an AST-validated `transform(grid)` function in an isolated subprocess."""
    ok_ast, reason = validate_arc_ast(code)
    if not ok_ast:
        return {"ok": False, "error": reason, "train_residual_bits": 1e6, "test_pred": None, "train_preds": []}

    payload = json.dumps({
        "code": code,
        "train_in": [inp for inp, _ in train_pairs],
        "test_in": test_in,
    })
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-S", "-c", _SANDBOX_RUNNER],
            input=payload,
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": "timeout", "train_residual_bits": 1e6, "test_pred": None, "train_preds": []}
    if proc.returncode != 0 or not proc.stdout.strip():
        err = (proc.stderr or "").strip().splitlines()[-1] if proc.stderr else f"rc={proc.returncode}"
        return {"ok": False, "error": err[:160], "train_residual_bits": 1e6, "test_pred": None, "train_preds": []}
    try:
        res = json.loads(proc.stdout)
    except json.JSONDecodeError:
        return {"ok": False, "error": "bad_json", "train_residual_bits": 1e6, "test_pred": None, "train_preds": []}

    train_preds = res.get("train_preds") or []
    test_pred = res.get("test_pred")
    if len(train_preds) != len(train_pairs) or test_pred is None:
        return {"ok": False, "error": "invalid_grid_output", "train_residual_bits": 1e6, "test_pred": None, "train_preds": train_preds}

    resid = sum(grid_residual_bits(pred, target) for pred, (_, target) in zip(train_preds, train_pairs))
    return {
        "ok": True,
        "error": "",
        "train_residual_bits": round(float(resid), 2),
        "train_exact_all": resid == 0.0,
        "test_pred": test_pred,
        "train_preds": train_preds,
    }


def _grid_diff_summary(
    train_pairs: list[tuple[list[list[int]], list[list[int]]]],
    train_preds: list[list[list[int]] | None],
) -> str:
    lines: list[str] = []
    for i, ((_, tgt), pred) in enumerate(zip(train_pairs, train_preds), 1):
        if pred == tgt:
            lines.append(f"Example {i}: EXACT MATCH")
        elif pred is None:
            lines.append(f"Example {i}: invalid/None grid returned")
        else:
            wrong = sum(
                1
                for r1, r2 in zip(pred, tgt)
                for a, b in zip(r1, r2)
                if a != b
            ) if len(pred) == len(tgt) and len(pred[0]) == len(tgt[0]) else -1
            lines.append(f"Example {i}: {wrong} mismatched cells; got {json.dumps(pred, separators=(',', ':'))}")
    return "\n".join(lines)


def solve_arc_item_program_mdl(
    url: str,
    model: str,
    item: FrontierItem,
    *,
    k_samples: int = 4,
    temperature: float = 0.6,
    effort: str = "medium",
    max_tokens: int = 2048,
    workers: int = 2,
    alpha_code: float = 0.6,
    refine_rounds: int = 1,
) -> dict[str, Any]:
    """Solve one 3-stage ARC-AGI-2 item via executable program synthesis + DeepMind MDL."""
    train_pairs, test_in = parse_arc_prompt(item.prompt)
    syn_prompt = build_program_synthesis_prompt(train_pairs, test_in)
    ref_grid = item.reference

    def _gen_one(s_idx: int, prompt_txt: str, temp: float) -> dict[str, Any]:
        res = query_model(url, model, prompt_txt, effort=effort, temperature=temp, max_tokens=max_tokens)
        code = extract_python_code(res["content"])
        ev = safe_exec_arc_program(code, train_pairs, test_in)
        ans_key = json.dumps(ev["test_pred"], separators=(",", ":")) if ev["test_pred"] is not None else f"__err_{s_idx}"
        passed = (ev["test_pred"] == ref_grid)
        return {
            "sample_idx": s_idx,
            "code": code,
            "trace": code or res["content"],
            "answer_key": ans_key,
            "test_pred": ev["test_pred"],
            "train_preds": ev["train_preds"],
            "train_residual_bits": float(ev["train_residual_bits"]),
            "train_exact_all": bool(ev.get("train_exact_all", False)),
            "exec_ok": bool(ev["ok"]),
            "error": ev["error"],
            "passed": bool(passed),
            "tokens": int(res["completion_tokens"]),
            "elapsed_s": float(res["elapsed_s"]),
        }

    if workers > 1:
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(workers, k_samples)) as ex:
            cands = list(ex.map(lambda i: _gen_one(i, syn_prompt, temperature), range(k_samples)))
    else:
        cands = [_gen_one(i, syn_prompt, temperature) for i in range(k_samples)]

    # Optional execution-feedback refinement strictly on training-example mismatches (zero test leakage!)
    refined_used = False
    for r_idx in range(max(0, int(refine_rounds))):
        if any(c["train_exact_all"] for c in cands):
            break
        best_partial = min(cands, key=lambda c: c["train_residual_bits"])
        if best_partial["code"]:
            fb = f"```python\n{best_partial['code']}\n```\n" + (
                _grid_diff_summary(train_pairs, best_partial["train_preds"])
                if best_partial["exec_ok"]
                else f"Execution error: {best_partial['error']}"
            )
            ref_prompt = build_program_synthesis_prompt(train_pairs, test_in, feedback=fb)
            ref_cand = _gen_one(k_samples + r_idx, ref_prompt, max(0.3, temperature - 0.2))
            cands.append(ref_cand)
            refined_used = True

    pass1_ok = bool(cands[0]["passed"]) if cands else False
    valid_cands = [c for c in cands if c["exec_ok"] and c["test_pred"] is not None]
    if valid_cands:
        counts: dict[str, int] = {}
        for c in valid_cands:
            counts[c["answer_key"]] = counts.get(c["answer_key"], 0) + 1
        maj_key = max(counts.keys(), key=lambda k: counts[k])
        maj_ok = any(c["passed"] for c in valid_cands if c["answer_key"] == maj_key)
    else:
        maj_ok = False

    ranked = rank_candidates_mdl(cands, alpha_code=alpha_code)
    mdl_top = ranked[0] if ranked else None
    mdl_ok = bool(mdl_top["passed"]) if mdl_top else False
    oracle_ok = any(c["passed"] for c in cands)
    any_train_exact = any(c["train_exact_all"] for c in cands)
    total_tok = sum(c["tokens"] for c in cands)

    return {
        "id": item.item_id,
        "split": item.split,
        "family": item.family,
        "pass1": pass1_ok,
        "majority_pass": maj_ok,
        "mdl_pass": mdl_ok,
        "oracle_pass": oracle_ok,
        "any_train_exact": any_train_exact,
        "refined_used": refined_used,
        "n_candidates": len(cands),
        "n_train_exact": sum(int(c["train_exact_all"]) for c in cands),
        "n_test_pass": sum(int(c["passed"]) for c in cands),
        "best_train_residual_bits": min(c["train_residual_bits"] for c in cands),
        "mdl_top_score": mdl_top["mdl_score"] if mdl_top else None,
        "mdl_top_train_exact": bool(mdl_top["train_exact_all"]) if mdl_top else False,
        "total_tokens": total_tok,
        "mean_tokens_per_sample": round(total_tok / max(len(cands), 1), 1),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--model", default="muse-glimmer-1.5")
    ap.add_argument("--splits", default="held_out,sealed_ood", help="Comma-separated splits (dev,held_out,sealed_ood)")
    ap.add_argument("--k-samples", type=int, default=4)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--effort", default="medium")
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--refine-rounds", type=int, default=1)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)

    want_splits = {s.strip() for s in args.splits.split(",") if s.strip()}
    arc_items = [it for it in build_frontier_100() if it.domain == "arc" and it.split in want_splits]
    print(f"=== ARC PROGRAM-SYNTHESIS TEST-TIME MDL ({len(arc_items)} items, K={args.k_samples}, refine={args.refine_rounds}) ===", flush=True)

    t0 = time.perf_counter()
    rows: list[dict[str, Any]] = []
    for idx, it in enumerate(arc_items, 1):
        row = solve_arc_item_program_mdl(
            args.url, args.model, it,
            k_samples=args.k_samples, temperature=args.temperature,
            effort=args.effort, max_tokens=args.max_tokens,
            workers=args.workers, refine_rounds=args.refine_rounds,
        )
        rows.append(row)
        print(
            f"  [{idx:2d}/{len(arc_items)}] {row['id']:32s} ({row['split']:10s}) "
            f"pass@1={int(row['pass1'])} maj={int(row['majority_pass'])} mdl={int(row['mdl_pass'])} "
            f"oracle={int(row['oracle_pass'])} tr_exact={row['n_train_exact']}/{row['n_candidates']} "
            f"tok/samp={row['mean_tokens_per_sample']}",
            flush=True,
        )

    n = max(len(rows), 1)
    summary = {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model": args.model,
        "splits": sorted(want_splits),
        "n_items": len(rows),
        "k_samples": args.k_samples,
        "refine_rounds": args.refine_rounds,
        "pass1_passed": sum(int(r["pass1"]) for r in rows),
        "majority_passed": sum(int(r["majority_pass"]) for r in rows),
        "mdl_passed": sum(int(r["mdl_pass"]) for r in rows),
        "oracle_passed": sum(int(r["oracle_pass"]) for r in rows),
        "any_train_exact": sum(int(r["any_train_exact"]) for r in rows),
        "mdl_pct": round(100.0 * sum(int(r["mdl_pass"]) for r in rows) / n, 1),
        "majority_pct": round(100.0 * sum(int(r["majority_pass"]) for r in rows) / n, 1),
        "pass1_pct": round(100.0 * sum(int(r["pass1"]) for r in rows) / n, 1),
        "mean_tokens_per_sample": round(sum(r["mean_tokens_per_sample"] for r in rows) / n, 1),
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "results": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"\n=== SUMMARY: pass@1={summary['pass1_passed']}/{len(rows)} ({summary['pass1_pct']}%), "
        f"maj={summary['majority_passed']}/{len(rows)} ({summary['majority_pct']}%), "
        f"MDL={summary['mdl_passed']}/{len(rows)} ({summary['mdl_pct']}%), "
        f"oracle={summary['oracle_passed']}/{len(rows)} (mean {summary['mean_tokens_per_sample']} tok/sample) ===",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
