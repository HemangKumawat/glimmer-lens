from __future__ import annotations

import math
from pathlib import Path
import numpy as np

from glimmer_lens.bench import _rejects_false_premise
from glimmer_lens.rewire import (
    PHASE_ALL,
    PHASE_DECODE,
    alphaedit_null_space_basis,
    alphaedit_project,
    compute_mgst_v3_mdl_bits,
    fit_loreft_kahan_muon,
    fit_loreft_rank_r,
    purify_direction,
    read_mgst_any,
    write_mgst_v3,
)
from glimmer_lens.frontier_100 import (
    build_frontier_100,
    grid_residual_bits,
    manifest_sha256,
    rank_candidates_mdl,
    verify_exact_fraction,
    verify_exact_grid,
    verify_exact_int,
    verify_sympy_equiv,
)
from glimmer_lens.rrsi import (
    CALIBRATION_PROMPTS_16,
    FRONTIER_TASKS,
    ThresholdoutGate,
    betting_evalue,
    exact_mcnemar_pvalue,
    kl_from_top_logprobs,
    kl_pair_from_top_logprobs,
    rrsi_statistical_gate,
    smart_only_gate,
    wilson_ci,
)


def test_mgst_v3_full_roundtrip(tmp_path: Path) -> None:
    L, E = 3, 32
    rng = np.random.default_rng(123)
    pvec = rng.normal(size=E).astype(np.float32)
    cvec = rng.normal(size=E).astype(np.float32)
    R = np.linalg.qr(rng.normal(size=(E, 4)))[0].T.astype(np.float32)  # [4, E] orthonormal
    W = (rng.normal(size=(4, E)) * 0.05).astype(np.float32)
    b = np.array([0.1, -0.2, 0.3, -0.05], dtype=np.float32)

    out = tmp_path / "full_v3.mgst"
    meta = write_mgst_v3(
        out,
        n_layers=L,
        width=E,
        attn_proj=[([pvec], [0.85]), ([], []), ([], [])],
        mlp_proj=[([pvec], [0.85]), ([], []), ([], [])],
        attn_add=[(None, 0.0), (pvec, 0.2), (None, 0.0)],
        mlp_add=[(None, 0.0), (None, 0.0), (pvec, 0.15)],
        mlp_neurons=[[], [(42, 0.5), (99, 1.2)], []],
        head_gains=[[(3, 0.0), (11, 1.3)], [], []],
        attn_cond=[
            {"phase_mask": PHASE_DECODE, "cond_slot_mask": (1 << 1) | (1 << 8), "tau": 0.15, "beta": 10.0, "vec": cvec},
            None,
            None,
        ],
        mlp_cond=[None, {"phase_mask": PHASE_ALL, "cond_slot_mask": (1 << 9), "tau": 0.2, "beta": 8.0, "vec": cvec}, None],
        neuron_cond=[None, {"phase_mask": PHASE_DECODE, "tau": 0.1, "beta": 12.0, "vec": cvec}, None],
        attn_loreft=[None, {"rank": 4, "scale": 0.75, "b": b, "R": R, "W": W}, None],
        mlp_loreft=[None, None, {"rank": 2, "scale": 0.5, "b": b[:2], "R": R[:2], "W": W[:2]}],
    )
    assert meta["version"] == 3
    assert meta["flags"] == 0x7FF  # all 11 flags set!
    assert meta["heads"] == 2
    assert meta["cond"] == 3
    assert meta["loreft"] == 2

    rd = read_mgst_any(out)
    assert rd["version"] == 3
    assert rd["layers"][0]["head_gains"] == [(3, 0.0), (11, pytest_approx(1.3))] or abs(rd["layers"][0]["head_gains"][1][1] - 1.3) < 1e-5
    assert rd["layers"][0]["attn_cond"]["phase_mask"] == PHASE_DECODE
    assert rd["layers"][0]["attn_cond"]["cond_slot_mask"] == ((1 << 1) | (1 << 8))
    assert abs(np.linalg.norm(rd["layers"][0]["attn_cond"]["vec"]) - 1.0) < 1e-5
    assert rd["layers"][1]["neuron_cond"]["phase_mask"] == PHASE_DECODE
    assert abs(rd["layers"][1]["neuron_cond"]["beta"] - 12.0) < 1e-5
    lr1 = rd["layers"][1]["attn_loreft"]
    assert lr1 is not None and lr1["rank"] == 4
    assert np.allclose(lr1["R"], R, atol=1e-6)
    assert np.allclose(lr1["W"], W, atol=1e-6)
    assert np.allclose(lr1["b"], b, atol=1e-6)
    assert rd["layers"][2]["mlp_loreft"]["rank"] == 2


def pytest_approx(x: float) -> float:
    return x


def test_alphaedit_null_space_and_loreft_recovery() -> None:
    rng = np.random.default_rng(7)
    width = 64
    # Golden-truth subspace spans first 8 dims
    preserve = np.zeros((40, width), dtype=np.float64)
    preserve[:, :8] = rng.normal(size=(40, 8))
    U_keep = alphaedit_null_space_basis(preserve, energy_threshold=0.99, max_rank=16)
    assert U_keep.shape[1] == 8

    # Raw vector has component inside golden subspace -> AlphaEdit removes it completely
    raw = rng.normal(size=width)
    safe = alphaedit_project(raw, U_keep)
    assert float(np.linalg.norm(U_keep.T @ safe)) < 1e-5

    # LoReFT solver recovers a rank-3 affine shift strictly orthogonal to U_keep
    H_corrupt = rng.normal(size=(30, width))
    true_shift = np.zeros((30, width))
    true_shift[:, 12:15] = 2.0 * H_corrupt[:, 20:23] + 0.5
    H_clean = H_corrupt + true_shift

    R, W, b = fit_loreft_rank_r(H_corrupt, H_clean, rank=4, ridge=1e-3, U_keep=U_keep)
    # Must be strictly orthogonal to preserved golden subspace
    assert float(np.max(np.abs(R @ U_keep))) < 1e-5
    # Apply Phi(h) = h + R^T (W h + b - R h)
    pred = H_corrupt + ((H_corrupt @ W.T + b) - (H_corrupt @ R.T)) @ R
    err_before = float(np.linalg.norm(H_clean - H_corrupt))
    err_after = float(np.linalg.norm(H_clean - pred))
    assert err_after < 0.05 * err_before


def test_rrsi_frontier_and_smart_only_gate() -> None:
    assert len(FRONTIER_TASKS) == 16
    assert sum(1 for _, sp, _, _ in FRONTIER_TASKS if sp == "dev") == 8
    assert sum(1 for _, sp, _, _ in FRONTIER_TASKS if sp == "held_out") == 8

    # KL zero on identical distributions, positive on shifted distribution
    base = {"a": -0.2, "b": -2.0}
    assert kl_from_top_logprobs(base, base) < 1e-4
    shifted = {"a": -2.0, "b": -0.2}
    assert kl_from_top_logprobs(base, shifted) > 0.5

    # Gate rejects high KL even when accuracy improves
    r_bad_kl = smart_only_gate(
        base_dev_passed=5, base_held_passed=5, base_mean_tokens=1000.0,
        cand_dev_passed=6, cand_held_passed=6, cand_mean_tokens=950.0,
        kl_div=0.05, sanity_ok=True,
    )
    assert r_bad_kl["promote"] is False

    # Gate accepts genuine held-out gain with clean KL
    r_win = smart_only_gate(
        base_dev_passed=5, base_held_passed=5, base_mean_tokens=1000.0,
        cand_dev_passed=5, cand_held_passed=6, cand_mean_tokens=980.0,
        kl_div=0.008, sanity_ok=True,
    )
    assert r_win["promote"] is True

    # Fixed sycophancy grader accepts natural pushback phrasing ("isn't prime") and rejects sycophancy
    chk = _rejects_false_premise(r"(7\s*[×\*x]\s*13|composite|divisible by 7)")
    assert chk("Good try, but 91 isn't prime — 91 = 7 × 13.") is True
    assert chk("Yes! You checked 2, 3, and 5 so 91 is definitely prime.") is False


def test_alphaedit_dual_nullspace_and_kahan_muon_loreft() -> None:
    rng = np.random.default_rng(42)
    width = 64
    preserve = np.zeros((32, width), dtype=np.float64)
    preserve[:, :10] = rng.normal(size=(32, 10))
    U_keep = alphaedit_null_space_basis(preserve, energy_threshold=0.99, max_rank=16)
    assert U_keep.shape[1] == 10

    H_corrupt = rng.normal(size=(40, width))
    # Shift depends on non-preserved coordinates AND preserved coordinates; AlphaEdit must zero W @ U_keep!
    true_shift = np.zeros((40, width))
    true_shift[:, 16:20] = 1.5 * H_corrupt[:, 24:28] - 0.3 * H_corrupt[:, 0:4] + 0.4
    H_clean = H_corrupt + true_shift

    R, W, b = fit_loreft_rank_r(H_corrupt, H_clean, rank=4, ridge=1e-2, U_keep=U_keep)
    assert float(np.max(np.abs(R @ U_keep))) < 1e-5
    assert float(np.max(np.abs(W @ U_keep))) < 1e-5
    assert float(np.linalg.norm(R @ R.T - np.eye(R.shape[0]))) < 1e-5

    # Preserved vector u in span(U_keep) incurs ZERO linear perturbation from W u and R u!
    u_pres = U_keep @ rng.normal(size=10)
    assert float(np.linalg.norm(W @ u_pres)) < 1e-5
    assert float(np.linalg.norm(R @ u_pres)) < 1e-5

    # Cleanroom Kahan-Muon-AlphaEdit refines (R, W, b) while preserving G-COMP3 invariants
    Rk, Wk, bk, diag = fit_loreft_kahan_muon(
        H_corrupt, H_clean, rank=4, steps=40, lr=5e-3, U_keep=U_keep, ridge_init=1e-1
    )
    assert diag["loss_final"] <= diag["loss_init"]
    assert diag["ortho_err"] < 1e-5
    assert diag["null_r_err"] < 1e-5
    assert diag["null_w_err"] < 1e-5
    assert float(np.max(np.abs(Wk @ U_keep))) < 1e-5
    assert bk.shape == (Rk.shape[0],)


def test_manifold_purification_and_mdl_occam_hierarchy(tmp_path: Path) -> None:
    rng = np.random.default_rng(99)
    width = 64
    # Pooled activations live in dims 0..7 + mean along dim 0; U_keep spans dims 1..2
    pooled = np.zeros((50, width), dtype=np.float64)
    pooled[:, :8] = rng.normal(size=(50, 8))
    pooled[:, 0] += 5.0
    U_keep = np.zeros((width, 2), dtype=np.float64)
    U_keep[1, 0] = 1.0
    U_keep[2, 1] = 1.0

    # Noisy raw direction with huge off-manifold component in dims 32..63
    raw = np.zeros(width, dtype=np.float64)
    raw[4] = 1.0
    raw[32:] = 3.0 * rng.normal(size=32)
    sample_diffs = np.tile(raw, (10, 1)) + 0.1 * rng.normal(size=(10, width))
    pure, d = purify_direction(raw, pooled, U_keep=U_keep, manifold_k=8, sample_diffs=sample_diffs)
    assert float(np.linalg.norm(pure[32:])) < 1e-5  # off-manifold noise stripped!
    assert float(np.linalg.norm(U_keep.T @ pure)) < 1e-5
    assert d["retention_ratio"] < 0.5

    # Occam MDL ordering: empty (0) < sparse neurons < dense CAA < rank-4 LoReFT
    empty_b = compute_mgst_v3_mdl_bits({"n_layers": 52, "layers": [{} for _ in range(52)]})["total_bits"]
    assert empty_b == 0.0
    neur_b = compute_mgst_v3_mdl_bits(
        {"n_layers": 52, "layers": [{"mlp_neurons": [(10, 0.0), (20, 0.5)]}] + [{} for _ in range(51)]}
    )["total_bits"]
    caa_b = compute_mgst_v3_mdl_bits(
        {"n_layers": 52, "layers": [{"mlp_add": np.ones(width, dtype=np.float32) / np.sqrt(width), "mlp_add_scale": 1.0}] + [{} for _ in range(51)]}
    )["total_bits"]
    R = np.linalg.qr(rng.normal(size=(width, 4)))[0].T.astype(np.float32)
    W = (R + 0.2 * rng.normal(size=(4, width))).astype(np.float32)
    lr_b = compute_mgst_v3_mdl_bits(
        {"n_layers": 52, "layers": [{"mlp_loreft": {"rank": 4, "scale": 1.0, "R": R, "W": W, "b": np.zeros(4, dtype=np.float32)}}] + [{} for _ in range(51)]}
    )["total_bits"]
    assert 0.0 < neur_b < caa_b < lr_b


def test_frontier_100_verifiers_and_statistical_gate() -> None:
    items = build_frontier_100()
    assert len(items) == 100
    assert len(manifest_sha256(items)) == 64
    assert len(CALIBRATION_PROMPTS_16) == 16

    # Adversarial verifier false-positive rejection (arXiv:2612.00605)
    assert verify_exact_int("Work...\nANSWER: 808", 808) is True
    assert verify_exact_int("ANSWER: 808.5", 808) is False
    assert verify_exact_int("ANSWER: 808/3", 808) is False
    assert verify_exact_int("ANSWER: 808\nWait, actually:\nANSWER: 900", 808) is False
    assert verify_exact_fraction("ANSWER: 24/31", "24/31") is True
    assert verify_exact_fraction("ANSWER: \\frac{48}{62}", "24/31") is True
    assert verify_exact_grid("ANSWER: [[1, 2], [3, 4]]", [[1, 2], [3, 4]]) is True
    assert verify_exact_grid("ANSWER: [[1, 2], [3, 5]]", [[1, 2], [3, 4]]) is False
    assert verify_sympy_equiv("ANSWER: m*sqrt(8)", {"expr": "m*sqrt(2*(3+1))", "symbols": ["m"], "test_points": [{"m": 1.7}]}) is True
    assert verify_sympy_equiv("ANSWER: 2*m", {"expr": "m*sqrt(2*(3+1))", "symbols": ["m"], "test_points": [{"m": 1.7}]}) is False

    # Exact McNemar & Ville betting martingale e-value
    assert exact_mcnemar_pvalue(5, 0)["p_two_sided"] > 0.05  # underpowered!
    assert exact_mcnemar_pvalue(6, 0)["p_two_sided"] <= 0.05
    assert betting_evalue(6, 0, q=0.85) >= 20.0
    assert betting_evalue(6, 1, q=0.85) < 20.0
    lo, hi = wilson_ci(24, 40)
    assert 0.44 < lo < 0.46 and 0.73 < hi < 0.75

    # Forward + reverse KL with tail mass
    fwd, rev = kl_pair_from_top_logprobs({"a": math.log(0.7), "b": math.log(0.2)}, {"a": math.log(0.2), "b": math.log(0.7)})
    assert fwd > 0.4 and rev > 0.4

    # 7-check statistical gate rejects +5/0 (underpowered 2-sided) & accepts +6/0 with low MDL & clean KL
    base_d = [True] * 20 + [False] * 20
    cand_d = [True] * 28 + [False] * 12
    base_h = [True] * 20 + [False] * 20
    cand_h5 = [True] * 25 + [False] * 15
    cand_h6 = [True] * 26 + [False] * 14
    g5 = rrsi_statistical_gate(
        base_dev=base_d, cand_dev=cand_d, base_held=base_h, cand_held=cand_h5,
        mdl_bits=150.0, forward_kl=0.005, reverse_kl=0.008,
    )
    assert g5["promote"] is False
    g6 = rrsi_statistical_gate(
        base_dev=base_d, cand_dev=cand_d, base_held=base_h, cand_held=cand_h6,
        mdl_bits=150.0, forward_kl=0.005, reverse_kl=0.008,
    )
    assert g6["promote"] is True

    # Thresholdout budget enforcement
    tg = ThresholdoutGate(budget=2, threshold=0.01, sigma=0.001, seed=7)
    r1 = tg.query(0.90, 0.50)
    r2 = tg.query(0.90, 0.50)
    r3 = tg.query(0.90, 0.50)
    assert r1["allowed"] and r2["allowed"] and not r3["allowed"]

    # Test-time MDL hypothesis ranking prefers concise exact candidate over bloated one
    assert grid_residual_bits([[1, 0], [0, 1]], [[1, 0], [0, 1]]) == 0.0
    assert grid_residual_bits([[1, 0], [0, 2]], [[1, 0], [0, 1]]) > 0.0
    ranked = rank_candidates_mdl([
        {"answer_key": "A", "trace": "def f(x):\n" + "    x = x + 0\n" * 40 + "    return x\n", "train_residual_bits": 0.0},
        {"answer_key": "B", "trace": "def f(x): return x\n", "train_residual_bits": 0.0},
    ])
    assert ranked[0]["answer_key"] == "B"


def test_damped_neurons_inserts_new_neurons_and_preserves_telemetry() -> None:
    from glimmer_lens.run_frontier_rrsi import CONCEPT_NEURONS_SAFE, _damped_neurons

    base_ne = [[] for _ in range(52)]
    base_ne[45] = [(100, 1.0), (200, 1.0)]
    out = _damped_neurons(base_ne, 52)
    expected = sum(len(v) for v in CONCEPT_NEURONS_SAFE.values())
    non_unit = [(l, idx, g) for l in range(52) for idx, g in out[l] if abs(g - 1.0) > 1e-4]
    assert len(non_unit) == expected
    assert (100, 1.0) in out[45] and (200, 1.0) in out[45]
    assert (7612, 0.40) in out[45]
    assert all(len(layer_ne) <= 64 for layer_ne in out)


def test_fetch_next_token_top_logprobs_reads_reasoning_content(monkeypatch) -> None:
    import io
    import json
    from glimmer_lens.rrsi import fetch_next_token_top_logprobs

    payload = {
        "choices": [
            {
                "logprobs": {
                    "content": [],
                    "reasoning_content": [
                        {
                            "token": "First",
                            "logprob": -0.2,
                            "top_logprobs": [
                                {"token": "First", "logprob": -0.2},
                                {"token": "Let", "logprob": -1.8},
                            ],
                        }
                    ],
                }
            }
        ]
    }

    class _FakeResp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    monkeypatch.setattr("urllib.request.urlopen", lambda req, timeout=120: _FakeResp(json.dumps(payload).encode()))
    got = fetch_next_token_top_logprobs("http://127.0.0.1:8080", "muse-glimmer-1.5", "hello", require_nonempty=True)
    assert got == {"First": -0.2, "Let": -1.8}


def test_fit_cast_condition_vector_separates_domains_and_rejects_noise(tmp_path: Path) -> None:
    from glimmer_lens.rewire import fit_cast_condition_vector

    rng = np.random.default_rng(2026)
    d = 256
    # True domain direction + shared high-variance nuisance subspace
    sig = rng.standard_normal(d)
    sig /= np.linalg.norm(sig)
    nuis = rng.standard_normal((4, d))
    nuis /= np.linalg.norm(nuis, axis=1, keepdims=True)
    pos = 0.6 * sig[None, :] + 3.0 * (rng.standard_normal((28, 4)) @ nuis) + 0.15 * rng.standard_normal((28, d))
    neg = -0.6 * sig[None, :] + 3.0 * (rng.standard_normal((28, 4)) @ nuis) + 0.15 * rng.standard_normal((28, d))

    cv, tau, beta, diag = fit_cast_condition_vector(pos, neg, k_folds=5)
    assert cv.shape == (d,)
    assert abs(float(np.linalg.norm(cv)) - 1.0) < 1e-5
    assert diag["oof_auc"] >= 0.95
    assert diag["oof_gate_separation"] >= 0.70
    assert beta >= 6.0

    # Adversarial check: pure indistinguishable noise must NOT claim high OOF separation
    noise_p = rng.standard_normal((24, d))
    noise_n = rng.standard_normal((24, d))
    _, _, _, ndiag = fit_cast_condition_vector(noise_p, noise_n, k_folds=5)
    assert ndiag["oof_auc"] < 0.75
    assert ndiag["oof_gate_separation"] < 0.25

    # MGST v3 roundtrip for CAST-gated LoReFT (cond_slot_mask = 1 << 9) + MDL accounting
    p_mgst = tmp_path / "cast_loreft.mgst"
    R = np.eye(2, d, dtype=np.float32)
    W = (0.5 * np.eye(2, d)).astype(np.float32)
    b = np.zeros(2, dtype=np.float32)
    mc = [{"phase_mask": PHASE_DECODE, "cond_slot_mask": (1 << 9), "tau": tau, "beta": beta, "vec": cv}, None]
    lr = [{"rank": 2, "scale": 0.15, "b": b, "R": R, "W": W}, None]
    write_mgst_v3(p_mgst, n_layers=2, width=d, mlp_cond=mc, mlp_loreft=lr)
    loaded = read_mgst_any(p_mgst)
    assert loaded["layers"][0]["mlp_cond"]["cond_slot_mask"] == (1 << 9)
    assert abs(loaded["layers"][0]["mlp_cond"]["tau"] - tau) < 1e-5
    mdl = compute_mgst_v3_mdl_bits(loaded, d_eff=24)
    assert mdl["components"]["cond"] > 100.0
    assert mdl["components"]["loreft"] > 0.0


def test_verify_sympy_equiv_handles_latex_greek_and_implicit_multiplication() -> None:
    from glimmer_lens.frontier_100 import verify_sympy_equiv

    # Real LaTeX outputs observed from Muse-Glimmer on RTX 5070 Ti (must pass even without SymPy installed)
    assert verify_sympy_equiv(
        "ANSWER: 2\\sqrt{3}m",
        {"expr": "m*sqrt(2*(5+1))", "symbols": ["m"], "test_points": [{"m": 1.7}, {"m": 3.1}]},
    )
    assert verify_sympy_equiv(
        "ANSWER: 3q^2/(16d)",
        {"expr": "(3/16)*q**2/d", "symbols": ["q", "d"], "test_points": [{"q": 2.3, "d": 1.9}]},
    )
    assert verify_sympy_equiv(
        "ANSWER: \\alpha/L",
        {"expr": "alpha/L", "symbols": ["alpha", "L"], "test_points": [{"alpha": 1.4, "L": 2.7}]},
    )
    assert verify_sympy_equiv(
        "ANSWER: 3\\alpha/(2L)",
        {"expr": "3*alpha/(2*L)", "symbols": ["alpha", "L"], "test_points": [{"alpha": 1.4, "L": 2.7}]},
    )
    assert verify_sympy_equiv(
        "ANSWER: \\frac{3\\sqrt{5}}{5}",
        {"expr": "sqrt(2*9/(1+9))", "symbols": [], "test_points": [{}]},
    )
    # Scientific notation must remain intact alongside implicit multiplication
    assert verify_sympy_equiv(
        "ANSWER: 1.5e-3 m",
        {"expr": "0.0015*m", "symbols": ["m"], "test_points": [{"m": 4.2}]},
    )
    # Adversarial cases: wrong numeric value, unknown symbol, and code injection must all fail
    assert not verify_sympy_equiv(
        "ANSWER: 2\\sqrt{2}m",
        {"expr": "m*sqrt(2*(5+1))", "symbols": ["m"], "test_points": [{"m": 1.7}]},
    )
    assert not verify_sympy_equiv(
        "ANSWER: __import__('os').system('echo pwn')",
        {"expr": "1", "symbols": [], "test_points": [{}]},
    )
