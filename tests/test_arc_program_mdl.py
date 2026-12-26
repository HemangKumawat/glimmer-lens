from __future__ import annotations

from glimmer_lens.arc_program_mdl import (
    build_program_synthesis_prompt,
    extract_python_code,
    parse_arc_prompt,
    safe_exec_arc_program,
    validate_arc_ast,
)
from glimmer_lens.frontier_100 import build_frontier_100, rank_candidates_mdl


def test_parse_all_30_arc_prompts_cleanly() -> None:
    arc_items = [it for it in build_frontier_100() if it.domain == "arc"]
    assert len(arc_items) == 30
    for it in arc_items:
        pairs, test_in = parse_arc_prompt(it.prompt)
        assert len(pairs) >= 2
        assert len(test_in) >= 3
        p_txt = build_program_synthesis_prompt(pairs, test_in)
        assert "def transform(grid):" in p_txt


def test_sandbox_blocks_imports_and_dunders() -> None:
    for bad in (
        "import os\ndef transform(grid): return grid",
        "from pathlib import Path\ndef transform(grid): return grid",
        "def transform(grid): return open('/etc/passwd')",
        "def transform(grid): return ().__class__.__mro__",
        "def transform(grid): return eval('1+1')",
        "def other(grid): return grid",
    ):
        ok, reason = validate_arc_ast(bad)
        assert not ok, f"Should have rejected: {bad}"
        assert reason != "ok"


def test_safe_exec_and_mdl_prefers_shortest_exact_program() -> None:
    pairs = [
        ([[1, 2], [3, 4]], [[3, 4], [1, 2]]),
        ([[0, 5], [6, 0]], [[6, 0], [0, 5]]),
    ]
    test_in = [[7, 8], [9, 0]]
    short_exact = "def transform(grid):\n    return [row[:] for row in reversed(grid)]\n"
    bloated_exact = (
        "def transform(grid):\n"
        + "    tmp = [[v + 0 for v in row] for row in grid]\n" * 12
        + "    return [row[:] for row in reversed(tmp)]\n"
    )
    wrong_short = "def transform(grid):\n    return [row[:] for row in grid]\n"

    ev_s = safe_exec_arc_program(short_exact, pairs, test_in)
    ev_b = safe_exec_arc_program(bloated_exact, pairs, test_in)
    ev_w = safe_exec_arc_program(wrong_short, pairs, test_in)

    assert ev_s["ok"] and ev_s["train_exact_all"] and ev_s["test_pred"] == [[9, 0], [7, 8]]
    assert ev_b["ok"] and ev_b["train_exact_all"]
    assert ev_w["ok"] and (not ev_w["train_exact_all"]) and ev_w["train_residual_bits"] > 0.0

    ranked = rank_candidates_mdl([
        {"name": "wrong_short", "answer_key": str(ev_w["test_pred"]), "trace": wrong_short, "train_residual_bits": ev_w["train_residual_bits"]},
        {"name": "bloated_exact", "answer_key": str(ev_b["test_pred"]), "trace": bloated_exact, "train_residual_bits": ev_b["train_residual_bits"]},
        {"name": "short_exact", "answer_key": str(ev_s["test_pred"]), "trace": short_exact, "train_residual_bits": ev_s["train_residual_bits"]},
    ])
    assert ranked[0]["name"] == "short_exact"
    assert ranked[1]["name"] == "bloated_exact"
    assert ranked[2]["name"] == "wrong_short"


def test_extract_python_code_picks_transform_block() -> None:
    txt = "Here is a note:\n```python\nx = 1\n```\nFinal:\n```python\ndef transform(grid):\n    return grid\n```"
    assert extract_python_code(txt).startswith("def transform(grid):")


def test_perception_summary_detects_orientation_without_test_leakage() -> None:
    from glimmer_lens.arc_program_mdl import extract_arc_perception_summary

    pairs = [
        ([[1, 2, 0], [3, 0, 0], [0, 0, 4]], [[0, 0, 4], [3, 0, 0], [1, 2, 0]]),
        ([[0, 5, 0], [0, 0, 6], [7, 0, 0]], [[7, 0, 0], [0, 0, 6], [0, 5, 0]]),
    ]
    summ = extract_arc_perception_summary(pairs)
    assert "flip_v=100%" in summ
    assert "nonzero_count_preserved" in summ
    # Ensure test input cell values (999) never appear in prompt
    p = build_program_synthesis_prompt(pairs, [[999, 0, 0], [0, 0, 0], [0, 0, 0]])
    assert "999" not in p
