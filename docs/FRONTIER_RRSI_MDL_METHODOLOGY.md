# Frontier RRSI × Basalt MGST v3 — `All_Science`-Audited Methodology & Engineering Spec

**Synthesized:** 2026-12-26 · **Evidence Base:** 39 verified primary sources (2015–2026) + `All_Science` empirical guard catalog (`G-OA07A`, `G-OA24B`, `G-COMP3`, `G-MM10`, `G-MM12`, `G-FV1`, `G-PUB1`, `G-PUB3`, `conj:021`, `op:martingale_ville_evalue_anytime`).

## 1. Five Pre-Run Bugs Fixed in `glimmer-lens`
1. **AlphaEdit Null-Space Leak on `W` + `κ²` Gram Normal Equation (`rewire.py:fit_loreft_rank_r`):**
   - Previously enforced `R U_keep = 0` but left `W U_keep != 0`, perturbing preserved activations `u ∈ span(U_keep)` by `R^T W u`. Fixed by right-projecting `H_c` and `W` onto `P_null = I - U_keep U_keep^T` (`‖R U_keep‖_∞ < 1e-5` AND `‖W U_keep‖_∞ < 1e-5`, `arXiv:2410.02355` Eq. 5).
   - Replaced `Xc @ Xc.T + ridge * I` normal equations (which square condition number `κ²`, `All_Science conj:021` / `G-MM10`) with FP64 thin SVD ridge solve `Xc = U S V^T`.
2. **Regex False-Positive Grading (`rrsi.py:_exact_int`):**
   - Replaced full-text `ANSWER:\s*{val}\b` (which falsely matches `808.5`, `808/3`, or an early superseded answer before self-correction) with final-line extraction + strict integer / SymPy algebraic / exact 2D matrix / Lean 4 kernel verifiers (`arXiv:2612.00605`, `G-PUB1`).
3. **Cumulative Residual-Stream Patch Ranking (`rrsi.py:run_causal_patch`):**
   - Replaced cumulative `|ld(l)|` ranking (which systematically biases toward late layers `L48..L51`) with **incremental write-in delta** `Δ_write(l) = (ld(l) - ld(l-1)) / (ld_clean - ld_corr)` per Heimersheim & Nanda (`arXiv:2404.15255`).
4. **3-Token KL Blindspot & Underpowered +1/8 Promotion (`rrsi.py:measure_kl_divergence`, `smart_only_gate`):**
   - Expanded calibration to 16 diverse prompts (physics, math, code, prose, safety) with both forward KL (`<= 0.025`) and reverse KL (`<= 0.035`) and explicit tail-mass probability accounting.
   - Replaced naive `+1/8` promotion (`p = 1.0`) with **7-check statistical + MDL promotion gate** (`rrsi_statistical_gate`): exact two-sided McNemar (`p <= 0.05/M`), anytime-valid betting e-value martingale `E_n(0.85) >= 20` (`All_Science op:martingale_ville_evalue_anytime`), multi-sample paired sign-flip permutation, Kraft-valid `compute_mgst_v3_mdl_bits` Occam penalty (`arXiv:2509.22445`), Thresholdout Held-Out query budget (`B <= 5`, `arXiv:1506.02629`), Wilson 95% CIs (`arXiv:2503.01747`), and single-shot Sealed OOD certification.
5. **Off-Manifold CAA Noise Amplification (`arXiv:2505.22411`, `arXiv:2608.25542`):**
   - Added `purify_direction()` projecting raw contrastive directions onto the top-`k` PCA activation manifold `U_eff`, orthogonalizing against pooled reasoning mean `(I - μ_L μ_L^T)` and AlphaEdit `U_keep`, and checking per-sample sign agreement `P(cos(Δh_i, v) > 0) >= 0.80`.

## 2. Cleanroom Kahan-Muon-AlphaEdit LoReFT (`fit_loreft_kahan_muon`)
- Exact FP64 Stiefel tangent gradient `G_R^tan = G_R - 0.5 (G_R R^T + R G_R^T) R` projected by `P_null = I - U_keep U_keep^T`.
- Nesterov momentum (`μ = 0.95`) + `MuonEq-R` row RMS equilibration (`arXiv:2603.28254`) + exact `r×r` FP64 polar factor (`r <= 4`, `< 50 μs`, `10^-15` orthogonality; or 5-step quintic Newton-Schulz, `arXiv:2502.16982`).
- Weight-side Kahan compensated updates (`arXiv:2010.06192`) eliminating sub-ULP sticking (`arXiv:2611.13545`) at KL-safe learning rates, followed by exact polar retraction onto `St(r, Null(U_keep))` and `G-COMP3` FP64 assertions (`‖R R^T - I‖_F < 1e-6`, `‖R U_keep‖_F < 1e-6`, `‖W U_keep‖_F < 1e-6`).

## 3. Unsaturated 100-Item Frontier Split (`40 Dev / 40 Held-Out / 20 Sealed OOD`)
- **Domain stratification:** 30 Parametric Competition Math (`12/12/6`, SymPy/exact int) + 30 3-Stage Compositional ARC-AGI-2 Grids (`12/12/6`, exact matrix equality + dihedral/color symmetry) + 24 Parametric Symbolic Physics (`10/10/4`, SymPy free-form equivalence — never multiple choice per `arXiv:2512.05954`) + 16 Formal Lean 4.36.0-rc2 Kernel Proofs (`6/6/4`, verified live by `lean`, zero `sorry`/`axiom`, per `arXiv:2603.26996` & `G-FV1`).
- **Strict Disjointness (`G-OA07A`):** Dev and Held-Out use independent parametric generator seeds; Sealed OOD uses **strictly disjoint template families** + clause perturbations (`GSM-Symbolic`, `arXiv:2410.05229`).
- **Power calibration (`N = 40` Held-Out):** Minimum exact 2-sided McNemar win is `b >= 6, c = 0` (`p = 0.03125`, `E_n(0.85) = 24.14`) or `b >= 8, c = 1` (`p = 0.03906`, `E_n = 20.93`). Multi-sample `K = 4` paired permutation cuts SE by `sqrt(1 - rho)`.
- **Test-Time MDL Hypothesis Ranking (`arXiv:2112.00848`, `arXiv:2512.06104`, `arXiv:2509.22445`):** Ranks candidate solutions by `L_code(p) + L(D_tr | p) - log2 freq_equiv(p)` over execution/verifier-consistent candidates.

## 4. Primary References (Selected Core)
`arXiv:2509.22445` (Shaw et al., MDL Transformers) · `arXiv:2512.06104` (CompressARC) · `arXiv:2404.03592` (ReFT/LoReFT) · `arXiv:2410.02355` (AlphaEdit) · `arXiv:2409.05907` (CAST) · `arXiv:2504.07986` (SEAL) · `arXiv:2505.22411` (Manifold Steering) · `arXiv:2608.25542` (Reflection Steering) · `arXiv:2501.17148` (AxBench) · `arXiv:2509.22067` (Rogue Scalpel) · `arXiv:2404.15255` (Activation Patching) · `arXiv:2506.19143` (Thought Anchors) · `arXiv:2502.16982` (Muon) · `arXiv:2603.28254` (MuonEq) · `arXiv:2010.06192` (Kahan BF16) · `arXiv:2611.13545` (BF16 Weight Sticking) · `arXiv:1506.02629` (Thresholdout) · `arXiv:2311.01453` (PPI++) · `arXiv:2503.01747` (Small-N LLM Eval CIs) · `arXiv:2411.00640` (Paired LLM Evals) · `arXiv:2505.11831` (ARC-AGI-2) · `arXiv:2410.05229` (GSM-Symbolic) · `arXiv:2512.05954` (SymPyBench) · `arXiv:2603.26996` (FormalProofBench) · `arXiv:2612.00605` (Math Verifier Audit).
