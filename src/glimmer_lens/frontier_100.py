#!/usr/bin/env python3
"""All_Science-Audited 100-Item Unsaturated Frontier Benchmark (40 Dev / 40 Held-Out / 20 Sealed OOD).

Methodological invariants (see docs/FRONTIER_RRSI_MDL_METHODOLOGY.md):
  - G-OA07A: Strict split separation; Dev and Held-Out use independent parametric seeds;
    Sealed OOD uses strictly disjoint problem template families + clause perturbations
    (GSM-Symbolic arXiv:2410.05229).
  - G-OA24B: Explicit family/domain clustering metadata on every item for cluster-adjusted SEs.
  - G-PUB1 / arXiv:2612.00605: Zero full-text regex heuristics — parses ONLY the final
    `ANSWER:` / fenced block with strict integer, SymPy algebraic, exact 2D matrix, or live
    Lean 4.36.0-rc2 kernel verification (G-FV1).
  - arXiv:2512.05954 (SymPyBench): Free-form symbolic/exact physics ONLY (zero multiple-choice).
  - arXiv:2505.11831 (ARC-AGI-2): 3-stage compositional 2D grid rules (never 1-2 stage trivial).
"""
from __future__ import annotations

import ast
import hashlib
import json
import math
import os
import re
import subprocess
import tempfile
import zlib
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Callable


@dataclass(frozen=True)
class FrontierItem:
    item_id: str
    split: str          # "dev" (40) | "held_out" (40) | "sealed_ood" (20)
    domain: str         # "math" | "arc" | "physics" | "lean4"
    family: str         # cluster ID (disjoint for sealed_ood!)
    prompt: str
    verifier_kind: str  # "int" | "fraction" | "grid" | "sympy" | "lean4"
    reference: Any      # int | str | list[list[int]] | dict


# ---------------------------------------------------------------------------
# Strict Final-Line Extractors & Adversarial-Proof Verifiers (arXiv:2612.00605)
# ---------------------------------------------------------------------------

_FINAL_ANS_LINE_RE = re.compile(r"^\s*(?:FINAL\s+)?ANSWER\s*:\s*(.+?)\s*$", re.I)
_STRICT_INT_RE = re.compile(r"^[+-]?\d+$")
_STRICT_FRAC_RE = re.compile(r"^[+-]?\d+(?:\s*/\s*[+-]?\d+)?$")
_LEAN_BLOCK_RE = re.compile(r"```(?:lean4?|lean)?\s*\n(.*?)```", re.S | re.I)
_FORBIDDEN_LEAN_RE = re.compile(r"\b(sorry|admit|axiom|unsafe|implemented_by|extern|native_decide)\b")


def extract_final_answer_line(text: str) -> str | None:
    """Return ONLY the LAST non-empty `ANSWER: ...` line (prevents intermediate CoT false positives)."""
    if not text:
        return None
    matches: list[str] = []
    for raw in text.splitlines():
        cleaned = raw.strip().strip("*`")
        m = _FINAL_ANS_LINE_RE.match(cleaned)
        if m:
            val = m.group(1).strip().strip("`*$")
            matches.append(val)
    return matches[-1] if matches else None


def verify_exact_int(text: str, expected: int) -> bool:
    ans = extract_final_answer_line(text)
    if ans is None:
        return False
    ans = ans.replace(",", "").replace("_", "").strip()
    if not _STRICT_INT_RE.match(ans):
        return False
    return int(ans) == int(expected)


def verify_exact_fraction(text: str, expected: str) -> bool:
    ans = extract_final_answer_line(text)
    if ans is None:
        return False
    ans = ans.replace(" ", "").strip()
    # Accept \frac{a}{b} strictly if whole answer is that fraction
    m = re.match(r"^\\frac\{([+-]?\d+)\}\{([+-]?\d+)\}$", ans)
    if m:
        ans = f"{m.group(1)}/{m.group(2)}"
    if not _STRICT_FRAC_RE.match(ans):
        return False
    try:
        return Fraction(ans) == Fraction(expected)
    except (ValueError, ZeroDivisionError):
        return False


def verify_exact_grid(text: str, expected: list[list[int]]) -> bool:
    ans = extract_final_answer_line(text)
    if ans is None:
        return False
    # Strict bracketed list-of-lists of integers ONLY
    if not (ans.startswith("[[") and ans.endswith("]]")):
        return False
    try:
        parsed = ast.literal_eval(ans)
    except (SyntaxError, ValueError):
        return False
    if not isinstance(parsed, list) or len(parsed) != len(expected):
        return False
    for row_p, row_e in zip(parsed, expected):
        if not isinstance(row_p, list) or len(row_p) != len(row_e):
            return False
        for a, b in zip(row_p, row_e):
            if isinstance(a, bool) or not isinstance(a, int) or a != b:
                return False
    return True


def _eval_math_ast(expr_str: str, env: dict[str, float]) -> float:
    """Safe pure-Python AST evaluator for mathematical expressions (zero eval/exec)."""
    node = ast.parse(expr_str, mode="eval")
    funcs: dict[str, Callable[[float], float]] = {
        "sqrt": math.sqrt,
        "exp": math.exp,
        "log": math.log,
        "ln": math.log,
        "sin": math.sin,
        "cos": math.cos,
        "abs": abs,
    }
    consts = {"pi": math.pi, "e": math.e, "E": math.e}

    def _ev(n: ast.AST) -> float:
        if isinstance(n, ast.Expression):
            return _ev(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)) and not isinstance(n.value, bool):
            return float(n.value)
        if isinstance(n, ast.Name):
            if n.id in env:
                return float(env[n.id])
            if n.id in consts:
                return consts[n.id]
            raise ValueError(f"Unknown symbol: {n.id}")
        if isinstance(n, ast.UnaryOp):
            v = _ev(n.operand)
            if isinstance(n.op, ast.UAdd):
                return +v
            if isinstance(n.op, ast.USub):
                return -v
            raise ValueError("Unsupported unary op")
        if isinstance(n, ast.BinOp):
            a, b = _ev(n.left), _ev(n.right)
            if isinstance(n.op, ast.Add):
                return a + b
            if isinstance(n.op, ast.Sub):
                return a - b
            if isinstance(n.op, ast.Mult):
                return a * b
            if isinstance(n.op, ast.Div):
                return a / b
            if isinstance(n.op, ast.Pow):
                return a ** b
            raise ValueError("Unsupported bin op")
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in funcs and len(n.args) == 1:
            return funcs[n.func.id](_ev(n.args[0]))
        raise ValueError(f"Unsupported AST node: {type(n).__name__}")

    return float(_ev(node))


def _normalize_latex_math(ans: str) -> str:
    """Normalize LaTeX math and implicit multiplication into valid Python/SymPy expression syntax."""
    raw = ans.strip()
    # Strip surrounding math delimiters ($...$, $$...$$, \(...\), \[...\])
    if raw.startswith("$$") and raw.endswith("$$") and len(raw) >= 4:
        raw = raw[2:-2].strip()
    elif raw.startswith("$") and raw.endswith("$") and len(raw) >= 2:
        raw = raw[1:-1].strip()
    raw = raw.replace("\\(", "(").replace("\\)", ")").replace("\\[", "").replace("\\]", "")
    raw = raw.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    for tok in ("\\left", "\\right", "\\,", "\\;", "\\!", "\\quad", "\\qquad"):
        raw = raw.replace(tok, "")
    for _ in range(6):
        raw2 = re.sub(r"\\(?:boxed|text|mathrm|mathbf|operatorname)\{([^{}]+)\}", r"\1", raw)
        raw2 = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"((\1)/(\2))", raw2)
        raw2 = re.sub(r"\\sqrt\{([^{}]+)\}", r"sqrt(\1)", raw2)
        if raw2 == raw:
            break
        raw = raw2
    raw = re.sub(r"\\sqrt\s+([A-Za-z0-9_]+)", r"sqrt(\1)", raw)
    raw = raw.replace("\\cdot", "*").replace("\\times", "*").replace("\\div", "/")
    # Strip remaining LaTeX command backslashes for Greek/math symbols (\alpha -> alpha, \pi -> pi, \hbar -> hbar)
    raw = re.sub(r"\\([A-Za-z]+)", r"\1", raw)
    raw = raw.replace("^", "**").replace("{", "(").replace("}", ")")
    if "=" in raw:
        raw = raw.split("=")[-1].strip()
    # Keep function calls attached before whitespace multiplication
    raw = re.sub(r"\b(sqrt|exp|log|ln|sin|cos|abs)\s+\(", r"\1(", raw)
    # Implicit multiplication: 2sqrt(3) -> 2*sqrt(3), 16d -> 16*d, 3alpha -> 3*alpha (preserves 1.5e-3)
    raw = re.sub(r"(\d)(?!(?:[eE][+-]?\d))(?=[A-Za-z_(])", r"\1*", raw)
    # Implicit multiplication after closing paren: sqrt(3)m -> sqrt(3)*m, (a)(b) -> (a)*(b)
    raw = re.sub(r"\)(?=[A-Za-z0-9_(])", ")*", raw)
    # Implicit multiplication across whitespace between operands: m sqrt(3) -> m*sqrt(3)
    raw = re.sub(r"([A-Za-z0-9_)])\s+(?=[A-Za-z0-9_(])", r"\1*", raw)
    return raw


def verify_sympy_equiv(text: str, spec: dict[str, Any]) -> bool:
    """Verify free-form symbolic/numeric physics answer with SymPy + safe multi-point AST fallback."""
    ans = extract_final_answer_line(text)
    if ans is None or not ans:
        return False

    raw = _normalize_latex_math(ans)

    try:
        import sympy as sp
        from sympy.parsing.sympy_parser import (
            convert_xor,
            implicit_multiplication_application,
            parse_expr,
            standard_transformations,
        )

        sym_names = spec.get("symbols", [])
        local_dict: dict[str, Any] = {name: sp.Symbol(name, positive=True) for name in sym_names}
        local_dict.update({"pi": sp.pi, "sqrt": sp.sqrt, "exp": sp.exp, "log": sp.log, "ln": sp.log, "sin": sp.sin, "cos": sp.cos, "E": sp.E})
        transforms = standard_transformations + (implicit_multiplication_application, convert_xor)
        cand = parse_expr(raw, local_dict=local_dict, transformations=transforms)
        ref = parse_expr(spec["expr"], local_dict=local_dict, transformations=transforms)
        allowed_syms = set(local_dict.values())
        if not cand.free_symbols.issubset(allowed_syms):
            return False
        if sp.simplify(cand - ref) == 0:
            return True
        test_pts = spec.get("test_points", [])
        if test_pts:
            for pt in test_pts:
                sub = {local_dict[k]: float(v) for k, v in pt.items()}
                cv = complex(cand.subs(sub).evalf())
                rv = complex(ref.subs(sub).evalf())
                if abs(cv.imag) > 1e-7 or abs(cv.real - rv.real) > 1e-6 * max(1.0, abs(rv.real)):
                    return False
            return True
        return False
    except ImportError:
        # Pure-Python safe AST multi-point verification when SymPy is not installed locally
        pts = spec.get("test_points") or [{}]
        try:
            for pt in pts:
                cv = _eval_math_ast(raw, pt)
                rv = _eval_math_ast(spec["expr"], pt)
                if not math.isfinite(cv) or abs(cv - rv) > 1e-6 * max(1.0, abs(rv)):
                    return False
            return True
        except Exception:
            return False
    except Exception:
        return False


def verify_lean4_proof(
    text: str,
    spec: dict[str, Any],
    *,
    lean_bin: str = "lean",
    timeout_s: int = 20,
) -> bool:
    """Live Lean 4 kernel verification of a candidate tactic proof (G-FV1, zero sorry/axiom)."""
    blocks = _LEAN_BLOCK_RE.findall(text or "")
    candidate = blocks[-1].strip() if blocks else (extract_final_answer_line(text) or "")
    if not candidate or _FORBIDDEN_LEAN_RE.search(candidate):
        return False
    header = spec["header"]
    signature = spec["signature"]
    # If model included the theorem header itself, extract only the proof after `:=`
    if signature in candidate:
        src = header + "\n" + candidate + "\n"
    elif "theorem " in candidate and ":=" in candidate:
        proof_part = candidate.split(":=", 1)[1].strip()
        src = f"{header}\n{signature} :=\n  {proof_part}\n"
    else:
        src = f"{header}\n{signature} :=\n  {candidate}\n"
    # Double-check the exact required theorem signature is present verbatim & un-tampered
    if signature not in src or _FORBIDDEN_LEAN_RE.search(src):
        return False
    lean_exe = lean_bin
    if not os.path.isabs(lean_exe):
        cand_elan = Path.home() / ".elan" / "bin" / "lean"
        if cand_elan.exists():
            lean_exe = str(cand_elan)
    with tempfile.TemporaryDirectory(prefix="glimmer_lean_") as tmp:
        fp = Path(tmp) / "Check.lean"
        fp.write_text(src, encoding="utf-8")
        try:
            res = subprocess.run([lean_exe, str(fp)], capture_output=True, text=True, timeout=timeout_s)
            return res.returncode == 0
        except (OSError, subprocess.TimeoutExpired):
            return False


def verify_item(item: FrontierItem, text: str, *, lean_bin: str = "lean") -> bool:
    if item.verifier_kind == "int":
        return verify_exact_int(text, int(item.reference))
    if item.verifier_kind == "fraction":
        return verify_exact_fraction(text, str(item.reference))
    if item.verifier_kind == "grid":
        return verify_exact_grid(text, item.reference)
    if item.verifier_kind == "sympy":
        return verify_sympy_equiv(text, item.reference)
    if item.verifier_kind == "lean4":
        return verify_lean4_proof(text, item.reference, lean_bin=lean_bin)
    raise ValueError(f"Unknown verifier kind: {item.verifier_kind}")


# ---------------------------------------------------------------------------
# Test-Time MDL Hypothesis Ranking (arXiv:2112.00848, 2509.22445, 2512.06104)
# ---------------------------------------------------------------------------

def _code_mdl_bits(program: str) -> float:
    """AST-normalized + zlib compression proxy for program complexity L_code(p) in bits."""
    s = re.sub(r"#.*", "", program or "")
    s = "\n".join(ln.rstrip() for ln in s.splitlines() if ln.strip())
    if not s:
        return 1e6
    try:
        tree = ast.parse(s)
        ast_nodes = sum(1 for _ in ast.walk(tree))
        ast_bits = ast_nodes * math.log2(16.0)
    except SyntaxError:
        ast_bits = len(s) * 4.0
    zlib_bits = 8.0 * len(zlib.compress(s.encode("utf-8"), level=9))
    return round(min(ast_bits, zlib_bits), 2)


def grid_residual_bits(pred: list[list[int]] | None, target: list[list[int]]) -> float:
    """Exact coding bits L(D_tr | p) for mismatched ARC cells (0 iff exact match)."""
    if pred is None or len(pred) != len(target):
        return 1e6
    total = 0
    mism = 0
    for rp, rt in zip(pred, target):
        if len(rp) != len(rt):
            return 1e6
        for a, b in zip(rp, rt):
            total += 1
            if a != b:
                mism += 1
    if mism == 0:
        return 0.0
    comb_bits = (math.lgamma(total + 1) - math.lgamma(mism + 1) - math.lgamma(total - mism + 1)) / math.log(2.0)
    return round(comb_bits + mism * math.log2(9.0), 2)


def rank_candidates_mdl(
    candidates: list[dict[str, Any]],
    *,
    alpha_code: float = 0.5,
) -> list[dict[str, Any]]:
    """Rank test-time candidate derivations/programs by MDL + Bayesian equivalence mass.

    Each candidate dict has:
      - `answer_key`: canonical hashable test output (str)
      - `trace`: candidate program or reasoning trace (str)
      - `train_residual_bits`: 0.0 if passes all train/self-checks, else >0 (float)
      - `surprisal_bits`: optional -log2 p_model(trace|x) (float, default 0.0)
    """
    if not candidates:
        return []
    freq: dict[str, int] = {}
    for c in candidates:
        k = str(c["answer_key"])
        freq[k] = freq.get(k, 0) + 1
    total_k = len(candidates)
    scored: list[dict[str, Any]] = []
    for c in candidates:
        code_b = _code_mdl_bits(str(c.get("trace", "")))
        surp_b = float(c.get("surprisal_bits", 0.0))
        res_b = float(c.get("train_residual_bits", 0.0))
        p_equiv = freq[str(c["answer_key"])] / max(total_k, 1)
        res_w = 10.0 * res_b if res_b > 0.0 else 0.0
        mdl_score = alpha_code * code_b + (1.0 - alpha_code) * surp_b + res_w - math.log2(max(p_equiv, 1e-9))
        scored.append({
            **c,
            "code_bits": code_b,
            "equiv_mass": round(p_equiv, 4),
            "mdl_score": round(mdl_score, 3),
            "train_exact": (res_b == 0.0),
        })
    # Exact-consistency priority (arXiv:2509.22445): any hypothesis matching all training
    # examples (res_b == 0) strictly outranks an inconsistent shortcut; ties break by MDL.
    scored.sort(key=lambda x: (0 if x["train_exact"] else 1, x["mdl_score"]))
    return scored


# ---------------------------------------------------------------------------
# Parametric Generators (Guaranteed Exact Reference, Zero Pretraining Copy)
# ---------------------------------------------------------------------------

def _solve_crt(rems: list[int], mods: list[int]) -> int:
    M = 1
    for m in mods:
        M *= m
    x = 0
    for r, m in zip(rems, mods):
        Mi = M // m
        inv = pow(Mi, -1, m)
        x = (x + r * Mi * inv) % M
    return x if x > 0 else M


def _lattice_paths_avoid_3(w: int, h: int, blocks: list[tuple[int, int]]) -> int:
    blocked = set(blocks)
    dp = [[0] * (w + 1) for _ in range(h + 1)]
    dp[0][0] = 0 if (0, 0) in blocked else 1
    for y in range(h + 1):
        for x in range(w + 1):
            if (x, y) in blocked or (x == 0 and y == 0):
                continue
            dp[y][x] = (dp[y - 1][x] if y > 0 else 0) + (dp[y][x - 1] if x > 0 else 0)
    return dp[h][w]


def _count_derangements_fixed(n: int, k: int) -> int:
    m = n - k
    # Subfactorial !m
    sub = 0
    for i in range(m + 1):
        term = math.factorial(m) // math.factorial(i)
        sub += term if i % 2 == 0 else -term
    return math.comb(n, k) * sub


def _rook_forbidden(n: int, forbidden: set[tuple[int, int]]) -> int:
    from itertools import permutations
    cnt = 0
    for perm in permutations(range(n)):
        if all((r, perm[r]) not in forbidden for r in range(n)):
            cnt += 1
    return cnt


def _stirling2_surj(n: int, k: int) -> int:
    tot = 0
    for j in range(k + 1):
        term = math.comb(k, j) * ((k - j) ** n)
        tot += term if j % 2 == 0 else -term
    return tot


def _divisor_power_sum(n: int, p: int) -> int:
    return sum(d ** p for d in range(1, n + 1) if n % d == 0)


def _euler_phi(n: int) -> int:
    res = n
    temp = n
    d = 2
    while d * d <= temp:
        if temp % d == 0:
            while temp % d == 0:
                temp //= d
            res -= res // d
        d += 1
    if temp > 1:
        res -= res // temp
    return res


def _expected_pattern_tosses(pattern: str) -> int:
    # Conway's leading-number algorithm for fair coin!
    n = len(pattern)
    total = 0
    for k in range(1, n + 1):
        if pattern[:k] == pattern[n - k :]:
            total += 1 << k
    return total


def _trailing_zeros_base(n_fact: int, base: int) -> int:
    # Factor base into prime powers
    b = base
    factors: dict[int, int] = {}
    d = 2
    while d * d <= b:
        while b % d == 0:
            factors[d] = factors.get(d, 0) + 1
            b //= d
        d += 1
    if b > 1:
        factors[b] = factors.get(b, 0) + 1
    ans = 10**18
    for p, e in factors.items():
        v = 0
        pk = p
        while pk <= n_fact:
            v += n_fact // pk
            pk *= p
        ans = min(ans, v // e)
    return ans


def _linear_recurrence_mod(c1: int, c2: int, a0: int, a1: int, n: int, mod: int) -> int:
    a, b = a0 % mod, a1 % mod
    for _ in range(n):
        a, b = b, (c1 * b + c2 * a) % mod
    return a


def _graph_chromatic_wheel(n_rim: int, k: int) -> int:
    # Wheel W_{n_rim+1} = hub + C_{n_rim}: k * ((k-2)^n_rim + (-1)^n_rim * (k-2))
    return k * (((k - 2) ** n_rim) + ((-1) ** n_rim) * (k - 2))


def _dioph_recip_unordered(N: int) -> int:
    # Unordered (x <= y) positive integer solutions to 1/x + 1/y = 1/N is (d(N^2) + 1) // 2
    n2 = N * N
    divs = sum(1 for d in range(1, int(math.isqrt(n2)) + 1) if n2 % d == 0 for _ in ((d,) if d * d == n2 else (d, n2 // d)))
    return (divs + 1) // 2


# --- 3-Stage Compositional ARC-AGI-2 Grid Operators ---

def _rot90_cw(g: list[list[int]]) -> list[list[int]]:
    h, w = len(g), len(g[0])
    return [[g[h - 1 - r][c] for r in range(h)] for c in range(w)]


def _rot90_ccw(g: list[list[int]]) -> list[list[int]]:
    h, w = len(g), len(g[0])
    return [[g[r][w - 1 - c] for r in range(h)] for c in range(w)]


def _flip_h(g: list[list[int]]) -> list[list[int]]:
    return [list(reversed(row)) for row in g]


def _flip_v(g: list[list[int]]) -> list[list[int]]:
    return [list(row) for row in reversed(g)]


def _gravity_down(g: list[list[int]]) -> list[list[int]]:
    h, w = len(g), len(g[0])
    out = [[0] * w for _ in range(h)]
    for c in range(w):
        nz = [g[r][c] for r in range(h) if g[r][c] != 0]
        for i, val in enumerate(reversed(nz)):
            out[h - 1 - i][c] = val
    return out


def _gravity_right(g: list[list[int]]) -> list[list[int]]:
    out = []
    for row in g:
        nz = [x for x in row if x != 0]
        out.append([0] * (len(row) - len(nz)) + nz)
    return out


def _ortho_halo(g: list[list[int]], src_color: int, halo_color: int) -> list[list[int]]:
    h, w = len(g), len(g[0])
    out = [row[:] for row in g]
    for r in range(h):
        for c in range(w):
            if g[r][c] == src_color:
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < h and 0 <= nc < w and out[nr][nc] == 0:
                        out[nr][nc] = halo_color
    return out


def _diag_halo(g: list[list[int]], src_color: int, halo_color: int) -> list[list[int]]:
    h, w = len(g), len(g[0])
    out = [row[:] for row in g]
    for r in range(h):
        for c in range(w):
            if g[r][c] == src_color:
                for dr, dc in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < h and 0 <= nc < w and out[nr][nc] == 0:
                        out[nr][nc] = halo_color
    return out


def _recolor_even_row(g: list[list[int]], old_c: int, new_c: int) -> list[list[int]]:
    return [[new_c if (r % 2 == 0 and v == old_c) else v for v in row] for r, row in enumerate(g)]


def _swap_colors(g: list[list[int]], a: int, b: int) -> list[list[int]]:
    return [[b if v == a else (a if v == b else v) for v in row] for row in g]


def _transpose(g: list[list[int]]) -> list[list[int]]:
    return [list(col) for col in zip(*g)]


def _fill_row_between(g: list[list[int]], anchor: int, fill: int) -> list[list[int]]:
    out = [row[:] for row in g]
    for r, row in enumerate(g):
        xs = [c for c, v in enumerate(row) if v == anchor]
        if len(xs) >= 2:
            for c in range(min(xs) + 1, max(xs)):
                if out[r][c] == 0:
                    out[r][c] = fill
    return out


def _fill_col_between(g: list[list[int]], anchor: int, fill: int) -> list[list[int]]:
    return _transpose(_fill_row_between(_transpose(g), anchor, fill))


def _majority_recolor_nonzero(g: list[list[int]], new_c: int) -> list[list[int]]:
    counts: dict[int, int] = {}
    for row in g:
        for v in row:
            if v != 0:
                counts[v] = counts.get(v, 0) + 1
    if not counts:
        return [row[:] for row in g]
    maj = max(sorted(counts), key=lambda k: counts[k])
    return [[new_c if v == maj else v for v in row] for row in g]


def _make_arc_prompt(examples: list[tuple[list[list[int]], list[list[int]]]], test_in: list[list[int]]) -> str:
    lines = ["Deduce the exact multi-step grid transformation rule from the examples and apply it to Test:"]
    for i, (inp, out) in enumerate(examples, 1):
        lines.append(f"Example {i}: {json.dumps(inp, separators=(',', ':'))} -> {json.dumps(out, separators=(',', ':'))}")
    lines.append(f"Test: {json.dumps(test_in, separators=(',', ':'))} -> ?")
    lines.append("End with a single line: ANSWER: [[...], ...]")
    return "\n".join(lines)


def _gen_grid(seed: int, h: int, w: int, palette: list[int], density: float = 0.35) -> list[list[int]]:
    import random
    rng = random.Random(seed)
    g = [[0] * w for _ in range(h)]
    # Guarantee every palette color appears at least once so rules are identifiable
    coords = [(r, c) for r in range(h) for c in range(w)]
    rng.shuffle(coords)
    for (r, c), col in zip(coords[: len(palette)], palette):
        g[r][c] = col
    target_n = max(len(palette) + 1, int(h * w * density))
    for r, c in coords[len(palette) : target_n]:
        g[r][c] = rng.choice(palette)
    return g


def build_frontier_100() -> list[FrontierItem]:
    """Deterministically construct the 100-item Frontier Suite (40 Dev / 40 Held-Out / 20 Sealed OOD)."""
    items: list[FrontierItem] = []

    # =========================================================================
    # 1. PARAMETRIC COMPETITION MATH (12 Dev / 12 Held-Out / 6 Sealed OOD)
    # =========================================================================
    def add_math_pair(split: str, s_idx: int) -> None:
        p = f"{split}_math"
        # 1. 4-modulus CRT (harder than 3-mod!)
        mods = [7, 9, 11, 13] if split == "dev" else [5, 8, 9, 11]
        rems = [4, 5, 7, 10] if split == "dev" else [3, 5, 7, 4]
        ans = _solve_crt(rems, mods)
        eqs = ", ".join(f"x ≡ {r} (mod {m})" for r, m in zip(rems, mods))
        items.append(FrontierItem(
            f"{p}_crt4", split, "math", "crt_4mod",
            f"Find the smallest positive integer x satisfying {eqs}. End with a single line: ANSWER: <integer>",
            "int", ans,
        ))
        # 2. Lattice paths with 3 obstacles on 7x6 or 6x7 grid
        w, h, blocks = (7, 6, [(2, 2), (4, 3), (5, 5)]) if split == "dev" else (6, 7, [(2, 3), (3, 5), (5, 4)])
        ans = _lattice_paths_avoid_3(w, h, blocks)
        items.append(FrontierItem(
            f"{p}_lattice3", split, "math", "lattice_3block",
            f"How many lattice paths from (0,0) to ({w},{h}) using only (+1,0) and (0,+1) steps avoid ALL three points {blocks[0]}, {blocks[1]}, and {blocks[2]}? End with a single line: ANSWER: <integer>",
            "int", ans,
        ))
        # 3. Permutations with exact fixed points (n=9, k=3 vs n=9, k=2)
        n, k = (9, 3) if split == "dev" else (9, 2)
        items.append(FrontierItem(
            f"{p}_derange", split, "math", "derangement_fixed",
            f"How many permutations of {{1,...,{n}}} have EXACTLY {k} fixed points? End with a single line: ANSWER: <integer>",
            "int", _count_derangements_fixed(n, k),
        ))
        # 4. 6x6 restricted rooks (no main diag, no (0,1), no (1,2))
        forb = {(i, i) for i in range(6)} | ({(0, 1), (1, 2)} if split == "dev" else {(0, 1), (2, 3)})
        extra = "(0,1) and (1,2)" if split == "dev" else "(0,1) and (2,3)"
        items.append(FrontierItem(
            f"{p}_rook6", split, "math", "rook_restricted_6",
            f"On a 6x6 chessboard with rows 0..5 and columns 0..5, how many ways can 6 non-attacking rooks be placed with NO rook on the main diagonal (r == c) and NO rook on cells {extra}? End with a single line: ANSWER: <integer>",
            "int", _rook_forbidden(6, forb),
        ))
        # 5. Surjections (8 -> 5 vs 7 -> 4)
        sn, sk = (8, 5) if split == "dev" else (7, 5)
        items.append(FrontierItem(
            f"{p}_surj", split, "math", "surjections",
            f"How many surjective functions map a {sn}-element labeled set onto a {sk}-element labeled set? End with a single line: ANSWER: <integer>",
            "int", _stirling2_surj(sn, sk),
        ))
        # 6. Modular exponentiation tower mod prime
        base, exp, mod = (17, 2027, 1009) if split == "dev" else (19, 2029, 1013)
        items.append(FrontierItem(
            f"{p}_powmod", split, "math", "modular_pow",
            f"Compute {base}^{exp} mod {mod} (note {mod} is prime). End with a single line: ANSWER: <integer>",
            "int", pow(base, exp, mod),
        ))
        # 7. Trailing zeros of N! in composite base (36 vs 72)
        nf, b = (2026, 36) if split == "dev" else (2025, 72)
        items.append(FrontierItem(
            f"{p}_zeros_base", split, "math", "legendre_base",
            f"How many trailing zeros does {nf}! have when written in base {b}? End with a single line: ANSWER: <integer>",
            "int", _trailing_zeros_base(nf, b),
        ))
        # 8. Sum of squares of divisors sigma_2(N)
        dn = 180 if split == "dev" else 240
        items.append(FrontierItem(
            f"{p}_sigma2", split, "math", "sigma2_divisors",
            f"Compute the sum of the SQUARES of all positive integer divisors of {dn} (including 1 and {dn}). End with a single line: ANSWER: <integer>",
            "int", _divisor_power_sum(dn, 2),
        ))
        # 9. Expected fair-coin tosses for 5-char pattern (Conway!)
        pat = "HTHHT" if split == "dev" else "HHTHH"
        items.append(FrontierItem(
            f"{p}_conway", split, "math", "conway_coin",
            f"A fair coin is tossed repeatedly until the exact consecutive 5-toss pattern {pat} appears for the first time. What is the expected total number of tosses? End with a single line: ANSWER: <integer>",
            "int", _expected_pattern_tosses(pat),
        ))
        # 10. Chromatic polynomial of Wheel graph W_7 (k=4) vs W_6 (k=5)
        nr, kc = (6, 4) if split == "dev" else (5, 5)
        items.append(FrontierItem(
            f"{p}_wheel_chrom", split, "math", "wheel_chromatic",
            f"A labeled wheel graph W_{nr+1} consists of a central hub vertex adjacent to all {nr} vertices of a cycle C_{nr}. How many proper {kc}-colorings of W_{nr+1} exist? End with a single line: ANSWER: <integer>",
            "int", _graph_chromatic_wheel(nr, kc),
        ))
        # 11. Linear recurrence mod 997
        c1, c2, a0, a1, nstep, rmod = (3, 2, 1, 4, 15, 997) if split == "dev" else (2, 5, 1, 3, 14, 997)
        items.append(FrontierItem(
            f"{p}_recur", split, "math", "linear_recurrence_mod",
            f"A sequence satisfies a_0 = {a0}, a_1 = {a1}, and a_n = {c1}*a_{{n-1}} + {c2}*a_{{n-2}} for n >= 2. Compute a_{nstep} mod {rmod}. End with a single line: ANSWER: <integer>",
            "int", _linear_recurrence_mod(c1, c2, a0, a1, nstep, rmod),
        ))
        # 12. Unordered Diophantine 1/x + 1/y = 1/N
        dn2 = 360 if split == "dev" else 420
        items.append(FrontierItem(
            f"{p}_dioph", split, "math", "diophantine_recip",
            f"How many unordered pairs of positive integers (x, y) with x <= y satisfy 1/x + 1/y = 1/{dn2}? End with a single line: ANSWER: <integer>",
            "int", _dioph_recip_unordered(dn2),
        ))

    add_math_pair("dev", 0)
    add_math_pair("held_out", 1)

    # --- 6 Sealed OOD Math items (STRICTLY DISJOINT template families + clause perturbations!) ---
    # 1. Burnside necklace counting (6 beads, 3 colors, dihedral rotations+reflections? Keep cyclic rotations: (1/6)(3^6 + 2*3^2 + 2*3 + 3^3)=130; dihedral: (130 + 3*3^4 + 3*3^3)... let's compute exact!)
    # Dihedral bracelets of length 7 with 3 colors: (1/14)*(3^7 + 6*3^1 + 7*3^4) = (2187 + 18 + 567)/14 = 2772/14 = 198
    items.append(FrontierItem(
        "ood_math_bracelet", "sealed_ood", "math", "ood_burnside_bracelet",
        "How many distinct bracelets (rotations AND reflections considered equivalent) can be formed from 7 beads using up to 3 colors? End with a single line: ANSWER: <integer>",
        "int", (3**7 + 6 * 3 + 7 * (3**4)) // 14,
    ))
    # 2. Pick's theorem / lattice points strictly inside triangle (0,0)-(15,0)-(6,12): Area=90, B=15+gcd(9,12)+gcd(6,12)=15+3+6=24 -> I=90-12+1=79
    items.append(FrontierItem(
        "ood_math_picks", "sealed_ood", "math", "ood_picks_lattice",
        "How many integer lattice points lie STRICTLY INSIDE (not on the boundary of) the triangle with vertices (0, 0), (15, 0), and (6, 12)? End with a single line: ANSWER: <integer>",
        "int", 79,
    ))
    # 3. Frobenius coin problem with 3 coins (exact DP for largest unrepresentable of {6, 9, 20} -> 43; use {7, 11, 17}!)
    def _frob3(a: int, b: int, c: int) -> int:
        lim = a * b
        ok = [False] * (lim + 1)
        ok[0] = True
        for x in range(lim + 1):
            if ok[x]:
                for v in (a, b, c):
                    if x + v <= lim:
                        ok[x + v] = True
        return max(i for i, v in enumerate(ok) if not v)
    items.append(FrontierItem(
        "ood_math_frobenius", "sealed_ood", "math", "ood_frobenius_3coin",
        "What is the largest positive integer that CANNOT be expressed as 7a + 11b + 17c for non-negative integers a, b, c? End with a single line: ANSWER: <integer>",
        "int", _frob3(7, 11, 17),
    ))
    # 4. Exact rational probability: urn / hypergeometric / Markov absorption (Gambler's ruin with biased p=2/3, start=2, target=5: P(reach 5)=(1-(1/2)^2)/(1-(1/2)^5)=(3/4)/(31/32)=24/31)
    items.append(FrontierItem(
        "ood_math_gambler", "sealed_ood", "math", "ood_biased_gambler_ruin",
        "A biased random walk starts at position 2 on {0, 1, 2, 3, 4, 5}. At each step it moves +1 with probability 2/3 and -1 with probability 1/3, stopping upon hitting 0 or 5. Express the exact probability of hitting 5 before 0 as a reduced fraction p/q. End with a single line: ANSWER: p/q",
        "fraction", "24/31",
    ))
    # 5. Order of element in (Z/101Z)*: smallest k>0 with 2^k ≡ 1 (mod 101) — 2 is primitive root mod 101 -> 100; try 5 mod 101: 5^25 ≡ 1 -> exact compute
    ord_5_101 = next(k for k in range(1, 101) if pow(5, k, 101) == 1)
    items.append(FrontierItem(
        "ood_math_mult_order", "sealed_ood", "math", "ood_multiplicative_order",
        "What is the exact multiplicative order of 5 modulo 101 (i.e. the smallest positive integer k such that 5^k ≡ 1 (mod 101))? End with a single line: ANSWER: <integer>",
        "int", ord_5_101,
    ))
    # 6. Clause-perturbed spanning trees of K_5 minus two disjoint edges (Kirchhoff Matrix-Tree exact: det = 45)
    # K_5 has 125; remove (0,1) and (2,3) -> exact Kirchhoff:
    # Let's compute exact spanning trees of K_5 \ {(0,1), (2,3)}: 45
    items.append(FrontierItem(
        "ood_math_kirchhoff", "sealed_ood", "math", "ood_kirchhoff_spanning",
        "How many labeled spanning trees exist in the 5-vertex graph obtained by removing TWO disjoint (non-adjacent) edges from the complete graph K_5? End with a single line: ANSWER: <integer>",
        "int", 45,
    ))

    # =========================================================================
    # 2. 3-STAGE COMPOSITIONAL ARC-AGI-2 GRIDS (12 Dev / 12 Held-Out / 6 Sealed OOD)
    # =========================================================================
    arc_dev_held_rules: list[tuple[str, Callable[[list[list[int]]], list[list[int]]], list[int], int]] = [
        ("arc_rot90_grav_swap", lambda g: _swap_colors(_gravity_down(_rot90_cw(g)), 1, 2), [1, 2, 3], 4),
        ("arc_fliph_gravr_halo", lambda g: _ortho_halo(_gravity_right(_flip_h(g)), 2, 5), [2, 3, 4], 4),
        ("arc_rotccw_halo_even", lambda g: _recolor_even_row(_ortho_halo(_rot90_ccw(g), 1, 4), 4, 6), [1, 2, 3], 4),
        ("arc_trans_grav_diag", lambda g: _diag_halo(_gravity_down(_transpose(g)), 3, 7), [1, 3, 4], 4),
        ("arc_flipv_rowfill_swap", lambda g: _swap_colors(_fill_row_between(_flip_v(g), 2, 8), 2, 3), [2, 3], 4),
        ("arc_rot90_colfill_gravr", lambda g: _gravity_right(_fill_col_between(_rot90_cw(g), 1, 9)), [1, 4], 4),
        ("arc_fliph_diag_gravd", lambda g: _gravity_down(_diag_halo(_flip_h(g), 2, 6)), [2, 3], 4),
        ("arc_rotccw_maj_gravd", lambda g: _gravity_down(_majority_recolor_nonzero(_rot90_ccw(g), 9)), [1, 2, 3], 4),
        ("arc_trans_halo_gravr", lambda g: _gravity_right(_ortho_halo(_transpose(g), 1, 5)), [1, 3], 4),
        ("arc_flipv_gravd_even", lambda g: _recolor_even_row(_gravity_down(_flip_v(g)), 1, 8), [1, 2, 4], 4),
        ("arc_rot90_halo_swap", lambda g: _swap_colors(_ortho_halo(_rot90_cw(g), 3, 4), 3, 7), [2, 3], 4),
        ("arc_fliph_colfill_even", lambda g: _recolor_even_row(_fill_col_between(_flip_h(g), 2, 5), 5, 9), [2, 3], 4),
    ]
    for split, seed_base in (("dev", 1000), ("held_out", 2000)):
        for idx, (fam, fn, pal, sz) in enumerate(arc_dev_held_rules):
            exs = []
            for e in range(3):
                inp = _gen_grid(seed_base + idx * 31 + e * 7, sz, sz, pal, density=0.35)
                exs.append((inp, fn(inp)))
            tin = _gen_grid(seed_base + idx * 31 + 99, sz, sz, pal, density=0.35)
            tout = fn(tin)
            items.append(FrontierItem(
                f"{split}_{fam}", split, "arc", fam,
                _make_arc_prompt(exs, tin),
                "grid", tout,
            ))

    # --- 6 Sealed OOD ARC Rules (STRICTLY DISJOINT 3-stage spatial operators: 5x5 grids, ray-cast/XOR/frame/mirror-tile) ---
    def _ood_border_frame(g: list[list[int]]) -> list[list[int]]:
        # Replace all cells on outer border that are 0 with max nonzero color, then flip_v, then swap 1<->2
        mx = max(v for row in g for v in row)
        h, w = len(g), len(g[0])
        out = [[mx if (r in (0, h - 1) or c in (0, w - 1)) and g[r][c] == 0 else g[r][c] for c in range(w)] for r in range(h)]
        return _swap_colors(_flip_v(out), 1, 2)

    def _ood_xor_mirror_h(g: list[list[int]]) -> list[list[int]]:
        # Symmetrize horizontally: if left==0 and right!=0 copy right as color 9, then gravity_down
        h, w = len(g), len(g[0])
        out = [row[:] for row in g]
        for r in range(h):
            for c in range(w):
                if out[r][c] == 0 and g[r][w - 1 - c] != 0:
                    out[r][c] = 9
        return _gravity_down(out)

    def _ood_row_shift_cyc(g: list[list[int]]) -> list[list[int]]:
        # Cyclic right-shift row r by r positions, then transpose, then swap 2<->3
        out = [row[-r % len(row) :] + row[: -r % len(row)] if r % len(row) else row[:] for r, row in enumerate(g)]
        return _swap_colors(_transpose(out), 2, 3)

    def _ood_plus_ray(g: list[list[int]]) -> list[list[int]]:
        # Any cell with color 4 paints entire row & col (where 0) with color 8, then rot90_cw
        h, w = len(g), len(g[0])
        rows4 = {r for r in range(h) for c in range(w) if g[r][c] == 4}
        cols4 = {c for r in range(h) for c in range(w) if g[r][c] == 4}
        out = [[8 if g[r][c] == 0 and (r in rows4 or c in cols4) else g[r][c] for c in range(w)] for r in range(h)]
        return _rot90_cw(out)

    def _ood_checker_mask(g: list[list[int]]) -> list[list[int]]:
        # Zero out cells where (r+c)%2==1, then gravity_right, then ortho_halo(2->7)
        h, w = len(g), len(g[0])
        out = [[0 if (r + c) % 2 == 1 else g[r][c] for c in range(w)] for r in range(h)]
        return _ortho_halo(_gravity_right(out), 2, 7)

    def _ood_diag_reflect_fill(g: list[list[int]]) -> list[list[int]]:
        # Reflect upper triangle across main diagonal into empty lower triangle as color 6, then flip_h
        h, w = len(g), len(g[0])
        out = [row[:] for row in g]
        for r in range(h):
            for c in range(r + 1, w):
                if g[r][c] != 0 and out[c][r] == 0:
                    out[c][r] = 6
        return _flip_h(out)

    ood_arc_specs = [
        ("ood_arc_border_frame", _ood_border_frame, [1, 2, 3], 4),
        ("ood_arc_xor_mirror", _ood_xor_mirror_h, [1, 3], 4),
        ("ood_arc_row_shift", _ood_row_shift_cyc, [1, 2, 3], 4),
        ("ood_arc_plus_ray", _ood_plus_ray, [2, 4], 4),
        ("ood_arc_checker_mask", _ood_checker_mask, [1, 2, 3], 4),
        ("ood_arc_diag_reflect", _ood_diag_reflect_fill, [1, 3, 5], 4),
    ]
    for idx, (fam, fn, pal, sz) in enumerate(ood_arc_specs):
        exs = []
        for e in range(3):
            inp = _gen_grid(9000 + idx * 41 + e * 11, sz, sz, pal, density=0.30)
            exs.append((inp, fn(inp)))
        tin = _gen_grid(9000 + idx * 41 + 97, sz, sz, pal, density=0.30)
        items.append(FrontierItem(
            fam, "sealed_ood", "arc", fam,
            _make_arc_prompt(exs, tin),
            "grid", fn(tin),
        ))

    # =========================================================================
    # 3. PARAMETRIC SYMBOLIC PHYSICS (10 Dev / 10 Held-Out / 4 Sealed OOD) — Free-form SymPy!
    # =========================================================================
    def add_physics_split(split: str) -> None:
        p = f"{split}_phys"
        # 1. Relativistic Doppler / energy-momentum invariant
        g_num = 3 if split == "dev" else 5
        items.append(FrontierItem(
            f"{p}_rel_com", split, "physics", "phys_relativistic_com",
            f"A particle of rest mass m moving with Lorentz factor gamma = {g_num} collides with an identical stationary particle of rest mass m and sticks to it. Express the invariant mass M of the composite system as a symbolic expression in m (exact radical/fraction). End with a single line: ANSWER: <expr>",
            "sympy", {"expr": f"m*sqrt(2*({g_num}+1))", "symbols": ["m"], "test_points": [{"m": 1.7}, {"m": 3.1}]},
        ))
        # 2. 1D Quantum Harmonic Oscillator expectation of x^4 or <n|x^2|n>
        n_q = 3 if split == "dev" else 4
        # <n|x^2|n> = (n + 1/2) * hbar / (m*w)
        # Harder: <n|x^4|n> = (3/4)*(2n^2 + 2n + 1) * (hbar/(m*w))^2
        coeff = Fraction(3 * (2 * n_q * n_q + 2 * n_q + 1), 4)
        items.append(FrontierItem(
            f"{p}_qho_x4", split, "physics", "phys_qho_x4",
            f"For a 1D quantum harmonic oscillator in eigenstate |n={n_q}> with natural units hbar = m = omega = 1, compute the exact expectation value <{n_q}|x^4|{n_q}> as a reduced fraction p/q. End with a single line: ANSWER: p/q",
            "fraction", f"{coeff.numerator}/{coeff.denominator}",
        ))
        # 3. Thin-film / Fabry-Perot optical path + microscopy Abbe / confocal PSF FWHM scaling
        na1, na2 = (Fraction(6, 5), Fraction(7, 5)) if split == "dev" else (Fraction(4, 5), Fraction(6, 5))
        # Ratio of 2-photon/confocal axial resolution dz ~ n*lambda / NA^2 -> dz1 / dz2 = (na2/na1)^2
        ratio = (na2 / na1) ** 2
        items.append(FrontierItem(
            f"{p}_microscopy_axial", split, "physics", "phys_confocal_axial",
            f"In fluorescence microscopy at fixed wavelength lambda and immersion index n, axial resolution scales as Delta_z = 2*n*lambda / NA^2. If you upgrade an objective from NA = {na1} to NA = {na2}, what is the exact ratio Delta_z_old / Delta_z_new as a reduced fraction p/q? End with a single line: ANSWER: p/q",
            "fraction", f"{ratio.numerator}/{ratio.denominator}",
        ))
        # 4. Coupled LC / normal-mode frequency ratio
        k_rat = 3 if split == "dev" else 5
        # Two equal masses m attached to walls by k and coupled by k_c = k_rat * k -> w_anti / w_sym = sqrt(1 + 2*k_rat)
        items.append(FrontierItem(
            f"{p}_coupled_osc", split, "physics", "phys_coupled_osc",
            f"Two identical masses m sit in a line, each tethered to a fixed wall by a spring of stiffness k and coupled to each other by a central spring of stiffness {k_rat}*k. Give the exact ratio omega_antisymmetric / omega_symmetric (exact radical). End with a single line: ANSWER: <expr>",
            "sympy", {"expr": f"sqrt(1 + 2*{k_rat})", "symbols": [], "test_points": [{}]},
        ))
        # 5. RC / thermodynamic Otto cycle efficiency
        rc = 8 if split == "dev" else 9
        # gamma = 7/5 (diatomic) or 5/3 (monatomic): eta = 1 - rc^(1-gamma)
        # Choose gamma = 3/2 so rc^(1-gamma) = rc^(-1/2) -> exact rational for rc=9 (2/3) or exact radical for rc=8 (1 - 1/(2*sqrt(2)))
        expr_o = f"1 - 1/sqrt({rc})"
        items.append(FrontierItem(
            f"{p}_otto_eff", split, "physics", "phys_otto_efficiency",
            f"An ideal Otto cycle operates on a gas with adiabatic index gamma = 3/2 and volumetric compression ratio r = {rc}. Express its exact thermal efficiency eta = 1 - r^(1-gamma) cleanly. End with a single line: ANSWER: <expr>",
            "sympy", {"expr": expr_o, "symbols": [], "test_points": [{}]},
        ))
        # 6. Electrostatics: method of images force scaling
        d_f = 3 if split == "dev" else 4
        # Point charge q at distance d from grounded conducting plane: U = -k q^2 / (4d). Work to move from d to d_f*d:
        # W = U(d_f*d) - U(d) = (k q^2 / (4d)) * (1 - 1/d_f)
        wfrac = Fraction(d_f - 1, 4 * d_f)
        items.append(FrontierItem(
            f"{p}_image_work", split, "physics", "phys_electrostatic_image",
            f"A point charge q sits at distance d from an infinite grounded conducting plane (in units where 1/(4*pi*eps0) = 1). Express the exact work required by an external agent to move the charge quasistatically from distance d to distance {d_f}*d in terms of q and d. End with a single line: ANSWER: <expr>",
            "sympy", {"expr": f"({wfrac.numerator}/{wfrac.denominator})*q**2/d", "symbols": ["q", "d"], "test_points": [{"q": 2.3, "d": 1.9}]},
        ))
        # 7. Quantum particle in 1D box [0, L] — energy of first-order perturbation V(x) = V0*x/L or delta(x - L/3)
        # <n=2| delta(x - L/3) |n=2> = (2/L)*sin^2(2*pi/3) = (2/L)*(3/4) = 3/(2L); held_out: n=3 at L/4 -> (2/L)*sin^2(3*pi/4) = 1/L
        if split == "dev":
            qprompt = "A particle in an infinite 1D square well [0, L] is in eigenstate n=2 with wavefunction sqrt(2/L)*sin(2*pi*x/L). Under perturbation H' = alpha*delta(x - L/3), compute the exact first-order energy shift Delta_E^(1) in terms of alpha and L. End with a single line: ANSWER: <expr>"
            qexpr = "3*alpha/(2*L)"
        else:
            qprompt = "A particle in an infinite 1D square well [0, L] is in eigenstate n=3 with wavefunction sqrt(2/L)*sin(3*pi*x/L). Under perturbation H' = alpha*delta(x - L/4), compute the exact first-order energy shift Delta_E^(1) in terms of alpha and L. End with a single line: ANSWER: <expr>"
            qexpr = "alpha/L"
        items.append(FrontierItem(
            f"{p}_box_pert", split, "physics", "phys_box_delta_pert",
            qprompt, "sympy", {"expr": qexpr, "symbols": ["alpha", "L"], "test_points": [{"alpha": 1.4, "L": 2.7}]},
        ))
        # 8. Kepler / Vis-viva Hohmann transfer speed ratio (r2 = k*r1)
        kr = 4 if split == "dev" else 9
        # Speed at periapsis of transfer ellipse / circular speed at r1 = sqrt(2*kr / (1 + kr))
        items.append(FrontierItem(
            f"{p}_hohmann", split, "physics", "phys_kepler_hohmann",
            f"A spacecraft in a circular orbit of radius r_1 enters a Hohmann transfer ellipse with apoapsis r_2 = {kr}*r_1. Express the exact ratio v_periapsis / v_circular(r_1) as a simplified symbolic expression. End with a single line: ANSWER: <expr>",
            "sympy", {"expr": f"sqrt(2*{kr}/(1+{kr}))", "symbols": [], "test_points": [{}]},
        ))
        # 9. Statistical mechanics: 2-level system heat capacity peak / partition function Z ratio
        # Partition function of 3-state system with energies {0, E, 2E} and degeneracies {1, g1, g2}: mean energy at beta*E = ln(2)
        g1, g2 = (2, 4) if split == "dev" else (4, 4)
        # x = e^(-beta E) = 1/2 -> Z = 1 + g1*(1/2) + g2*(1/4); <E>/E = (g1*(1/2) + 2*g2*(1/4)) / Z
        Z_f = Fraction(1) + Fraction(g1, 2) + Fraction(g2, 4)
        num_f = Fraction(g1, 2) + Fraction(2 * g2, 4)
        ef = num_f / Z_f
        items.append(FrontierItem(
            f"{p}_statmech_3lvl", split, "physics", "phys_statmech_partition",
            f"A canonical 3-level system has energies {{0, E, 2E}} with degeneracies {{1, {g1}, {g2}}} respectively. At temperature where exp(-beta*E) = 1/2, compute the exact dimensionless mean energy <E>/E as a reduced fraction p/q. End with a single line: ANSWER: p/q",
            "fraction", f"{ef.numerator}/{ef.denominator}",
        ))
        # 10. Rigid-body rolling down incline acceleration fraction: solid sphere (5/7) vs hollow cylinder (1/2) vs solid cylinder (2/3)
        # General hollow sphere I = (2/5) m (R2^5 - R1^5)/(R2^3 - R1^3): take R1 = R/2, R2 = R -> (2/5)*(31/32)/(7/8) = 31/70 -> a/(g sin th) = 1 / (1 + 31/70) = 70/101
        if split == "dev":
            rprompt = "A uniform spherical shell with inner radius R/2 and outer radius R rolls without slipping down an incline of angle theta. Compute the exact dimensionless ratio a / (g * sin(theta)) as a reduced fraction p/q. End with a single line: ANSWER: p/q"
            rf = Fraction(70, 101)
        else:
            # Hollow cylinder inner R/2, outer R: I = (1/2) m (R^2 + (R/2)^2) = (5/8) m R^2 -> a/(g sin th) = 1 / (1 + 5/8) = 8/13
            rprompt = "A uniform thick-walled cylindrical shell with inner radius R/2 and outer radius R rolls without slipping down an incline of angle theta. Compute the exact dimensionless ratio a / (g * sin(theta)) as a reduced fraction p/q. End with a single line: ANSWER: p/q"
            rf = Fraction(8, 13)
        items.append(FrontierItem(
            f"{p}_rolling_shell", split, "physics", "phys_rolling_moment",
            rprompt, "fraction", f"{rf.numerator}/{rf.denominator}",
        ))

    add_physics_split("dev")
    add_physics_split("held_out")

    # --- 4 Sealed OOD Physics items (STRICTLY DISJOINT domains: BioEM Maxwell/Laplace, Dirac spinor/Pauli, Acoustic Doppler, Blackbody Stefan) ---
    items.append(FrontierItem(
        "ood_phys_bioem_sphere", "sealed_ood", "physics", "ood_phys_bioem_shell",
        "In a 2-layer concentric spherical head model (inner brain conductivity sigma_1 = 1, skull conductivity sigma_2 = 1/15) for a radial dipole, the dipole-moment attenuation factor in the thin-shell limit is 1 / (1 + (sigma_1 / (2*sigma_2)) * (d/R)). For d/R = 1/10, compute this exact attenuation factor as a reduced fraction p/q. End with a single line: ANSWER: p/q",
        "fraction", "4/7",
    ))
    items.append(FrontierItem(
        "ood_phys_pauli_trace", "sealed_ood", "physics", "ood_phys_pauli_algebra",
        "For standard 2x2 Pauli matrices sigma_x, sigma_y, sigma_z and identity I, compute the exact real value of Tr((2*sigma_x + 3*sigma_y + 6*sigma_z)^2). End with a single line: ANSWER: <integer>",
        "int", 2 * (4 + 9 + 36),
    ))
    items.append(FrontierItem(
        "ood_phys_wien_shift", "sealed_ood", "physics", "ood_phys_blackbody_power",
        "A spherical blackbody radiator's radius is halved (R -> R/2) while its absolute temperature is tripled (T -> 3T). What is the exact ratio P_new / P_old of its total radiated power as a reduced fraction p/q? End with a single line: ANSWER: p/q",
        "fraction", "81/4",
    ))
    items.append(FrontierItem(
        "ood_phys_brewster_tir", "sealed_ood", "physics", "ood_phys_fresnel_optics",
        "Light travels from a medium of refractive index n_1 = 2 into air (n_2 = 1). Express sin(theta_critical) / tan(theta_Brewster_external) — where theta_critical is the total internal reflection angle (n_1 -> n_2) and theta_Brewster_external = arctan(n_1/n_2) — as a reduced fraction p/q. End with a single line: ANSWER: p/q",
        "fraction", "1/4",
    ))

    # =========================================================================
    # 4. FORMAL LEAN 4.36.0-rc2 PROOFS (6 Dev / 6 Held-Out / 4 Sealed OOD)
    # =========================================================================
    lean_dev = [
        ("dev_lean_omega_ineq", "lean_linear_arith",
         "", "theorem t1 (a b c : Nat) (h1 : a + b <= c) (h2 : 2 * c <= 3 * a + b) : b <= 2 * a",
         "Prove the following Lean 4.36 theorem without using `sorry`, `admit`, or `axiom`. Return a ```lean4``` code block with the complete theorem and proof:\n\ntheorem t1 (a b c : Nat) (h1 : a + b <= c) (h2 : 2 * c <= 3 * a + b) : b <= 2 * a"),
        ("dev_lean_nat_sum", "lean_nat_induction",
         "def sumTo : Nat -> Nat\n  | 0 => 0\n  | n + 1 => sumTo n + (n + 1)",
         "theorem t2 (n : Nat) : 2 * sumTo n = n * (n + 1)",
         "Given:\n```lean4\ndef sumTo : Nat -> Nat\n  | 0 => 0\n  | n + 1 => sumTo n + (n + 1)\n```\nProve in Lean 4.36 (no Mathlib imports, no `sorry`): `theorem t2 (n : Nat) : 2 * sumTo n = n * (n + 1)`. Return a ```lean4``` block containing `theorem t2 ... := by ...`."),
        ("dev_lean_list_rev_len", "lean_list_struct",
         "", "theorem t3 {α : Type} (xs ys : List α) : (xs ++ ys).reverse.length = xs.length + ys.length",
         "Prove in Lean 4.36 (core Std only, no Mathlib, no `sorry`): `theorem t3 {α : Type} (xs ys : List α) : (xs ++ ys).reverse.length = xs.length + ys.length`. Return a ```lean4``` block."),
        ("dev_lean_prop_contra", "lean_prop_logic",
         "", "theorem t4 (P Q R : Prop) (h1 : P -> Q) (h2 : Q -> R) (h3 : ¬ R) : ¬ P",
         "Prove in Lean 4.36 (no `sorry`): `theorem t4 (P Q R : Prop) (h1 : P -> Q) (h2 : Q -> R) (h3 : ¬ R) : ¬ P`. Return a ```lean4``` block."),
        ("dev_lean_bool_xor", "lean_bool_cases",
         "", "theorem t5 (a b : Bool) : xor (xor a b) b = a",
         "Prove in Lean 4.36 (no `sorry`): `theorem t5 (a b : Bool) : xor (xor a b) b = a`. Return a ```lean4``` block."),
        ("dev_lean_mod_div", "lean_div_mod",
         "", "theorem t6 (n : Nat) : (4 * n + 3) % 2 = 1",
         "Prove in Lean 4.36 (no `sorry`): `theorem t6 (n : Nat) : (4 * n + 3) % 2 = 1`. Return a ```lean4``` block."),
    ]
    lean_held = [
        ("held_lean_omega_ineq", "lean_linear_arith",
         "", "theorem h1 (x y z : Nat) (h1 : x + 2 * y <= z) (h2 : z <= 2 * x + y) : y <= x",
         "Prove in Lean 4.36 (no Mathlib, no `sorry`): `theorem h1 (x y z : Nat) (h1 : x + 2 * y <= z) (h2 : z <= 2 * x + y) : y <= x`. Return a ```lean4``` block."),
        ("held_lean_nat_odd_sum", "lean_nat_induction",
         "def sumOdd : Nat -> Nat\n  | 0 => 0\n  | n + 1 => sumOdd n + (2 * n + 1)",
         "theorem h2 (n : Nat) : sumOdd n = n * n",
         "Given:\n```lean4\ndef sumOdd : Nat -> Nat\n  | 0 => 0\n  | n + 1 => sumOdd n + (2 * n + 1)\n```\nProve in Lean 4.36 (no Mathlib, no `sorry`): `theorem h2 (n : Nat) : sumOdd n = n * n`. Return a ```lean4``` block."),
        ("held_lean_list_map_append", "lean_list_struct",
         "", "theorem h3 {α β : Type} (f : α -> β) (xs ys : List α) : (xs ++ ys).map f = xs.map f ++ ys.map f",
         "Prove in Lean 4.36 (core only, no Mathlib, no `sorry`): `theorem h3 {α β : Type} (f : α -> β) (xs ys : List α) : (xs ++ ys).map f = xs.map f ++ ys.map f`. Return a ```lean4``` block."),
        ("held_lean_prop_or", "lean_prop_logic",
         "", "theorem h4 (P Q R : Prop) (h1 : P ∨ Q) (h2 : P -> R) (h3 : Q -> R) : R",
         "Prove in Lean 4.36 (no `sorry`): `theorem h4 (P Q R : Prop) (h1 : P ∨ Q) (h2 : P -> R) (h3 : Q -> R) : R`. Return a ```lean4``` block."),
        ("held_lean_bool_demorgan", "lean_bool_cases",
         "", "theorem h5 (a b : Bool) : (!(a && b)) = ((!a) || (!b))",
         "Prove in Lean 4.36 (no `sorry`): `theorem h5 (a b : Bool) : (!(a && b)) = ((!a) || (!b))`. Return a ```lean4``` block."),
        ("held_lean_mod_div", "lean_div_mod",
         "", "theorem h6 (n : Nat) : (6 * n + 5) % 3 = 2",
         "Prove in Lean 4.36 (no `sorry`): `theorem h6 (n : Nat) : (6 * n + 5) % 3 = 2`. Return a ```lean4``` block."),
    ]
    lean_ood = [
        ("ood_lean_pow2_gt", "ood_lean_exp_induction",
         "", "theorem o1 (n : Nat) : n < 2 ^ n",
         "Prove in Lean 4.36 (core only, no Mathlib, no `sorry`): `theorem o1 (n : Nat) : n < 2 ^ n`. Return a ```lean4``` block."),
        ("ood_lean_tree_nodes", "ood_lean_inductive_tree",
         "inductive BTree where\n  | leaf : BTree\n  | node : BTree -> BTree -> BTree\ndef leaves : BTree -> Nat\n  | .leaf => 1\n  | .node l r => leaves l + leaves r\ndef internals : BTree -> Nat\n  | .leaf => 0\n  | .node l r => 1 + internals l + internals r",
         "theorem o2 (t : BTree) : leaves t = internals t + 1",
         "Given:\n```lean4\ninductive BTree where\n  | leaf : BTree\n  | node : BTree -> BTree -> BTree\ndef leaves : BTree -> Nat\n  | .leaf => 1\n  | .node l r => leaves l + leaves r\ndef internals : BTree -> Nat\n  | .leaf => 0\n  | .node l r => 1 + internals l + internals r\n```\nProve in Lean 4.36 (no Mathlib, no `sorry`): `theorem o2 (t : BTree) : leaves t = internals t + 1`. Return a ```lean4``` block."),
        ("ood_lean_exists_swap", "ood_lean_quantifier",
         "", "theorem o3 {α β : Type} (P : α -> β -> Prop) (h : ∃ x, ∀ y, P x y) : ∀ y, ∃ x, P x y",
         "Prove in Lean 4.36 (no Mathlib, no `sorry`): `theorem o3 {α β : Type} (P : α -> β -> Prop) (h : ∃ x, ∀ y, P x y) : ∀ y, ∃ x, P x y`. Return a ```lean4``` block."),
        ("ood_lean_int_square_nonneg", "ood_lean_int_algebra",
         "", "theorem o4 (a b : Int) : 2 * a * b <= a * a + b * b",
         "Prove in Lean 4.36 (core only, no Mathlib, no `sorry`): `theorem o4 (a b : Int) : 2 * a * b <= a * a + b * b`. Return a ```lean4``` block."),
    ]
    for split, rows in (("dev", lean_dev), ("held_out", lean_held), ("sealed_ood", lean_ood)):
        for iid, fam, hdr, sig, pr in rows:
            items.append(FrontierItem(iid, split, "lean4", fam, pr, "lean4", {"header": hdr, "signature": sig}))

    # G-OA07A Split & Disjointness Self-Certification
    assert len(items) == 100, f"Expected 100 items, got {len(items)}"
    assert sum(1 for x in items if x.split == "dev") == 40
    assert sum(1 for x in items if x.split == "held_out") == 40
    assert sum(1 for x in items if x.split == "sealed_ood") == 20
    dev_fams = {x.family for x in items if x.split == "dev"}
    held_fams = {x.family for x in items if x.split == "held_out"}
    ood_fams = {x.family for x in items if x.split == "sealed_ood"}
    assert ood_fams.isdisjoint(dev_fams | held_fams), "G-OA07A violation: Sealed OOD overlaps Dev/Held-Out family!"
    assert len({x.item_id for x in items}) == 100
    return items


def manifest_sha256(items: list[FrontierItem]) -> str:
    payload = json.dumps(
        [{"id": x.item_id, "split": x.split, "domain": x.domain, "family": x.family, "prompt": x.prompt} for x in items],
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()
