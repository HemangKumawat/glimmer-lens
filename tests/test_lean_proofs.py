from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pytest


def test_lean_4_glimmer_invariants_zero_sorry() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    proof_file = repo_root / "proof" / "GlimmerInvariants.lean"
    assert proof_file.exists()
    src = proof_file.read_text(encoding="utf-8")
    # Strip block and line comments before scanning for forbidden proof bypasses
    no_block = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
    no_comments = re.sub(r"--.*", "", no_block)
    assert not re.search(r"\b(sorry|admit|axiom)\b", no_comments), "Forbidden proof bypass in GlimmerInvariants.lean"
    theorems = re.findall(r"^theorem\s+(\w+)", no_comments, flags=re.MULTILINE)
    assert len(theorems) >= 28, f"Expected >= 28 theorems, found {len(theorems)}"

    lean_bin = shutil.which("lean") or str(Path.home() / ".elan" / "bin" / "lean")
    if not Path(lean_bin).exists():
        pytest.skip("lean binary not installed in this environment")
    proc = subprocess.run([lean_bin, str(proof_file)], capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, f"Lean verification failed:\n{proc.stdout}\n{proc.stderr}"
    assert "warning:" not in (proc.stdout + proc.stderr).lower(), f"Lean warnings present:\n{proc.stdout}\n{proc.stderr}"
