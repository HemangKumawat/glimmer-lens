#!/usr/bin/env python3
"""Composable MGST v2 Rewiring Compiler & Contrastive Direction Extractor for Muse Glimmer 1.5.

Supports:
  1. MGST v2 binary format (backwards-compatible with MGST v1):
     - Up to K_MAX=8 orthonormal orthogonal-projection vectors per sublayer (attn / mlp)
     - Composed FP32 additive steering vector per sublayer (attn / mlp)
     - Sparse surgical SwiGLU MLP neuron gain/ablation edits: (neuron_idx, gain) per layer
  2. Modified Gram-Schmidt orthogonalization when stacking multiple removal directions
     (e.g. refusal + sycophancy + overthinking) so projections never double-subtract.
  3. Contrastive Activation Addition (CAA / SEAL) direction extraction with per-layer SNR
     and split-half cosine stability diagnostics from museglimmer-probe activation cubes.
  4. Direct surgical neuron masking from a glimmer-scan neuron atlas JSON.
"""

from __future__ import annotations

import argparse
import json
import math
import struct
from pathlib import Path
from typing import Any

import numpy as np

from glimmer_lens.audit import read_mgst

MGST_MAGIC = b"MGST"
K_MAX_PROJ = 8
K_MAX_LOREFT_RANK = 4

PHASE_PREFILL = 1
PHASE_DECODE = 2
PHASE_ALL = 3

FLAG_ATTN_PROJ = 1 << 0
FLAG_MLP_PROJ = 1 << 1
FLAG_ATTN_ADD = 1 << 2
FLAG_MLP_ADD = 1 << 3
FLAG_MLP_NEURONS = 1 << 4
FLAG_HEAD_GAINS = 1 << 5
FLAG_ATTN_COND = 1 << 6
FLAG_MLP_COND = 1 << 7
FLAG_NEURON_COND = 1 << 8
FLAG_ATTN_LOREFT = 1 << 9
FLAG_MLP_LOREFT = 1 << 10


def alphaedit_null_space_basis(
    preserve_acts: np.ndarray,
    *,
    energy_threshold: float = 0.95,
    max_rank: int = 128,
) -> np.ndarray:
    """Compute orthonormal basis U_keep [width, r] spanning preserved capabilities (AlphaEdit, arXiv:2410.02355).

    Args:
        preserve_acts: FP32/FP64 matrix [N, width] of golden-truth / core-reasoning activations.
    Returns:
        U_keep [width, r] FP64 matrix with orthonormal columns (U_keep.T @ U_keep = I).
    """
    X = np.asarray(preserve_acts, dtype=np.float64)
    if X.ndim != 2 or X.shape[0] == 0:
        raise ValueError(f"Expected 2D non-empty [N, width] activations, got {X.shape}")
    # SVD on centered or raw second-moment activations (preserve exact span of keys)
    _, s, vt = np.linalg.svd(X, full_matrices=False)
    e = s * s
    tot = float(np.sum(e))
    if tot <= 1e-18:
        return np.zeros((X.shape[1], 0), dtype=np.float64)
    cum = np.cumsum(e) / tot
    r = int(np.searchsorted(cum, energy_threshold) + 1)
    r = max(1, min(r, max_rank, vt.shape[0]))
    return vt[:r].T.copy()


def alphaedit_project(delta: np.ndarray, U_keep: np.ndarray | None) -> np.ndarray:
    """Project a vector [width] or row-matrix [k, width] into the null space (I - U_keep U_keep^T)."""
    arr = np.asarray(delta, dtype=np.float64)
    if U_keep is None or U_keep.size == 0:
        return arr.astype(np.float32)
    U = np.asarray(U_keep, dtype=np.float64)
    if arr.ndim == 1:
        proj = arr - U @ (U.T @ arr)
    elif arr.ndim == 2:
        proj = arr - (arr @ U) @ U.T
    else:
        raise ValueError(f"Expected 1D or 2D delta, got shape {arr.shape}")
    return proj.astype(np.float32)


def fit_loreft_rank_r(
    corrupt_h: np.ndarray,
    clean_h: np.ndarray,
    *,
    rank: int = 4,
    ridge: float = 1e-2,
    U_keep: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Closed-form SVD-ridge LoReFT (arXiv:2404.03592) with full AlphaEdit null-space protection.

    Finds orthonormal rows R [r, width], linear map W [r, width], and bias b [r] such that:
        Phi(h) = h + R^T (W h + b - R h)
    maps corrupt_h -> clean_h inside the top-r causal difference subspace while enforcing BOTH
    R @ U_keep = 0 AND W @ U_keep = 0 (AlphaEdit arXiv:2410.02355 Eq. 5), using FP64 thin SVD
    ridge (avoiding kappa^2 normal-equation squaring, All_Science conj:021 / G-MM10).
    """
    H_c = np.asarray(corrupt_h, dtype=np.float64)
    H_t = np.asarray(clean_h, dtype=np.float64)
    if H_c.ndim != 2 or H_c.shape != H_t.shape:
        raise ValueError(f"Expected matching [N, width] arrays, got {H_c.shape} vs {H_t.shape}")
    n, width = H_c.shape
    r = max(1, min(int(rank), K_MAX_LOREFT_RANK, n, width))

    U_k = np.asarray(U_keep, dtype=np.float64) if (U_keep is not None and U_keep.size > 0) else None

    diff = H_t - H_c
    if U_k is not None:
        diff = diff - (diff @ U_k) @ U_k.T
    _, s, vt = np.linalg.svd(diff, full_matrices=False)
    if s.size == 0 or s[0] <= 1e-12:
        return np.zeros((0, width), dtype=np.float32), np.zeros((0, width), dtype=np.float32), np.zeros((0,), dtype=np.float32)
    eff_r = int(np.sum(s > 1e-6 * s[0]))
    r = max(1, min(r, eff_r))
    R = vt[:r].copy()  # [r, width] orthonormal rows
    if U_k is not None:
        clean_rows: list[np.ndarray] = []
        for row in R:
            v = row - U_k @ (U_k.T @ row)
            for q in clean_rows:
                v = v - float(np.dot(v, q)) * q
            nrm = float(np.linalg.norm(v))
            if nrm > 1e-6:
                clean_rows.append(v / nrm)
        if not clean_rows:
            return np.zeros((0, width), dtype=np.float32), np.zeros((0, width), dtype=np.float32), np.zeros((0,), dtype=np.float32)
        R = np.stack(clean_rows, axis=0)

    # Project inputs onto P_null = I - U_k U_k^T so W @ U_k == 0 by construction!
    H_c_null = H_c - (H_c @ U_k) @ U_k.T if U_k is not None else H_c
    Y = H_t @ R.T  # [N, r]
    mu_x = H_c_null.mean(axis=0, keepdims=True)
    mu_y = Y.mean(axis=0, keepdims=True)
    Xc = H_c_null - mu_x
    Yc = Y - mu_y
    # Thin FP64 SVD ridge solve (never squares condition number kappa!)
    u_svd, s_svd, vt_svd = np.linalg.svd(Xc, full_matrices=False)
    filt = s_svd / (s_svd * s_svd + float(ridge))
    W_T = vt_svd.T @ (filt[:, None] * (u_svd.T @ Yc))  # [width, r]
    if U_k is not None:
        W_T = W_T - U_k @ (U_k.T @ W_T)
    W = W_T.T  # [r, width]
    b = (mu_y - mu_x @ W_T).reshape(-1)
    # G-COMP3 FP64 invariant certification before returning FP32
    if U_k is not None:
        if float(np.max(np.abs(R @ U_k))) > 1e-5 or float(np.max(np.abs(W @ U_k))) > 1e-5:
            raise RuntimeError("AlphaEdit null-space invariant violated in fit_loreft_rank_r")
    if float(np.linalg.norm(R @ R.T - np.eye(R.shape[0]))) > 1e-5:
        raise RuntimeError("Stiefel orthonormality invariant violated in fit_loreft_rank_r")
    return R.astype(np.float32), W.astype(np.float32), b.astype(np.float32)


def _exact_polar_rows(M: np.ndarray, *, eps: float = 1e-12) -> np.ndarray:
    """Machine-precision FP64 polar factor O = (M M^T)^{-1/2} M for wide small-rank matrices [r, d]."""
    A = np.asarray(M, dtype=np.float64)
    S = A @ A.T
    S = 0.5 * (S + S.T)
    eigvals, eigvecs = np.linalg.eigh(S)
    inv_sqrt = np.where(eigvals > eps, 1.0 / np.sqrt(np.maximum(eigvals, eps)), 0.0)
    return (eigvecs * inv_sqrt[None, :]) @ eigvecs.T @ A


def fit_loreft_kahan_muon(
    corrupt_h: np.ndarray,
    clean_h: np.ndarray,
    *,
    rank: int = 4,
    steps: int = 80,
    lr: float = 2e-3,
    momentum: float = 0.95,
    weight_decay: float = 1e-3,
    sample_weights: np.ndarray | None = None,
    U_keep: np.ndarray | None = None,
    ridge_init: float = 1e-2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Cleanroom Kahan-Muon-AlphaEdit LoReFT optimizer (arXiv:2502.16982, 2603.28254, 2010.06192, 2410.02355).

    Optimizes (R, W, b) on St(r, Null(U_keep)) x Null(U_keep) with:
      - Warm-start from SVD-ridge fit_loreft_rank_r
      - Riemannian Stiefel tangent gradient on R + P_null projection on both R and W
      - MuonEq-R row RMS equilibration + exact FP64 r x r polar orthogonalization
      - Kahan compensated parameter updates eliminating sub-ULP sticking
      - FP64 invariant certification (G-COMP3: ||R R^T - I||, ||R U_keep||, ||W U_keep|| < 1e-5)
    """
    H_c = np.asarray(corrupt_h, dtype=np.float64)
    H_t = np.asarray(clean_h, dtype=np.float64)
    n, width = H_c.shape
    U_k = np.asarray(U_keep, dtype=np.float64) if (U_keep is not None and U_keep.size > 0) else None

    if sample_weights is None:
        w_vec = np.full((n, 1), 1.0 / max(n, 1), dtype=np.float64)
    else:
        wv = np.asarray(sample_weights, dtype=np.float64).reshape(n, 1)
        w_vec = wv / max(float(wv.sum()), 1e-12)

    R0, W0, b0 = fit_loreft_rank_r(H_c, H_t, rank=rank, ridge=ridge_init, U_keep=U_k)
    if R0.shape[0] == 0:
        return R0, W0, b0, {"steps": 0, "loss_init": 0.0, "loss_final": 0.0}

    R = R0.astype(np.float64)
    W = W0.astype(np.float64)
    b = b0.astype(np.float64)
    r = R.shape[0]

    def _pnull_rows(M: np.ndarray) -> np.ndarray:
        return M - (M @ U_k) @ U_k.T if U_k is not None else M

    def _retract_stiefel_null(M: np.ndarray) -> np.ndarray:
        P = _pnull_rows(M)
        O = _exact_polar_rows(P)
        if U_k is not None:
            O = _exact_polar_rows(_pnull_rows(O))
        return O

    def _loss(Rm: np.ndarray, Wm: np.ndarray, bv: np.ndarray) -> float:
        delta = (H_c @ Wm.T + bv[None, :]) - (H_c @ Rm.T)
        pred = H_c + delta @ Rm
        err = pred - H_t
        return float(np.sum(w_vec * (err * err)))

    loss_init = _loss(R, W, b)
    best_loss = loss_init
    best_state = (R.copy(), W.copy(), b.copy())

    M_W = np.zeros_like(W)
    M_R = np.zeros_like(R)
    C_W = np.zeros_like(W)
    C_R = np.zeros_like(R)
    m_b = np.zeros_like(b)
    v_b = np.zeros_like(b)
    C_b = np.zeros_like(b)
    rms_scale = 0.2 * math.sqrt(float(max(r, width)))
    lr_eff = float(lr) / max(rms_scale, 1.0)

    for t in range(1, max(int(steps), 1) + 1):
        # Forward: pred = H_c + ((H_c W^T + b) - H_c R^T) R
        D_mat = (H_c @ W.T + b[None, :]) - (H_c @ R.T)  # [N, r]
        err = (H_c + D_mat @ R) - H_t  # [N, d]
        w_err = 2.0 * w_vec * err  # [N, d]

        # Gradients wrt D_mat, W, b, R
        g_D = w_err @ R.T  # [N, r]
        G_W = _pnull_rows(g_D.T @ H_c)  # [r, d]
        g_b = g_D.sum(axis=0)  # [r]
        G_R_eucl = _pnull_rows((D_mat.T @ w_err) - (g_D.T @ H_c))  # [r, d]
        # Riemannian Stiefel tangent projection
        sym = 0.5 * (G_R_eucl @ R.T + R @ G_R_eucl.T)
        G_R_tan = _pnull_rows(G_R_eucl - sym @ R)

        # Nesterov momentum
        M_W = _pnull_rows(momentum * M_W + G_W)
        M_W_nest = momentum * M_W + G_W
        M_R = _pnull_rows(momentum * M_R + G_R_tan)
        M_R_nest = momentum * M_R + G_R_tan

        # MuonEq-R row equilibration + exact polar orthogonalization
        def _muon_ortho(M_mat: np.ndarray) -> np.ndarray:
            row_n = np.linalg.norm(M_mat, axis=1, keepdims=True)
            if float(np.max(row_n)) < 1e-12:
                return np.zeros_like(M_mat)
            M_eq = M_mat / np.maximum(row_n, 1e-12)
            return _exact_polar_rows(M_eq)

        O_W = _pnull_rows(_muon_ortho(M_W_nest))
        O_R_raw = _muon_ortho(M_R_nest)
        O_R = _pnull_rows(O_R_raw - 0.5 * (O_R_raw @ R.T + R @ O_R_raw.T) @ R)

        # Kahan-compensated update on W
        U_W = -lr_eff * (rms_scale * O_W + weight_decay * W)
        Y_W = U_W - C_W
        S_W = W + Y_W
        C_W = (S_W - W) - Y_W
        W = _pnull_rows(S_W)

        # Kahan-compensated update on R + Stiefel/null retraction
        U_R = -lr_eff * (0.25 * rms_scale * O_R)
        Y_R = U_R - C_R
        S_R = R + Y_R
        C_R = (S_R - R) - Y_R
        R = _retract_stiefel_null(S_R)

        # Scalar AdamW + Kahan on bias b
        m_b = 0.9 * m_b + 0.1 * g_b
        v_b = 0.999 * v_b + 0.001 * (g_b * g_b)
        mh = m_b / (1.0 - 0.9 ** t)
        vh = v_b / (1.0 - 0.999 ** t)
        U_b = -lr * mh / (np.sqrt(vh) + 1e-8)
        Y_b = U_b - C_b
        S_b = b + Y_b
        C_b = (S_b - b) - Y_b
        b = S_b

        cur_loss = _loss(R, W, b)
        if cur_loss < best_loss:
            best_loss = cur_loss
            best_state = (R.copy(), W.copy(), b.copy())

    R, W, b = best_state
    ortho_err = float(np.linalg.norm(R @ R.T - np.eye(r)))
    null_r_err = float(np.max(np.abs(R @ U_k))) if U_k is not None else 0.0
    null_w_err = float(np.max(np.abs(W @ U_k))) if U_k is not None else 0.0
    if ortho_err > 1e-5 or null_r_err > 1e-5 or null_w_err > 1e-5:
        raise RuntimeError(
            f"G-COMP3 invariant failed: ortho={ortho_err:.2e}, null_R={null_r_err:.2e}, null_W={null_w_err:.2e}"
        )
    diag = {
        "steps": int(steps),
        "rank": int(r),
        "loss_init": round(loss_init, 6),
        "loss_final": round(best_loss, 6),
        "ortho_err": ortho_err,
        "null_r_err": null_r_err,
        "null_w_err": null_w_err,
    }
    return R.astype(np.float32), W.astype(np.float32), b.astype(np.float32), diag


def purify_direction(
    raw_dir: np.ndarray,
    pooled_acts: np.ndarray,
    *,
    U_keep: np.ndarray | None = None,
    manifold_k: int = 32,
    sample_diffs: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, float]]:
    """Manifold + Reflection Steering purification (arXiv:2505.22411, arXiv:2608.25542, arXiv:2410.02355).

    Projects `raw_dir` onto the top-k PCA subspace of `pooled_acts` to strip off-manifold noise,
    orthogonalizes against the pooled reasoning mean (I - mu mu^T) and AlphaEdit `U_keep`, and
    computes retention ratio & per-sample directional agreement P(cos(Delta h_i, v) > 0).
    """
    v0 = np.asarray(raw_dir, dtype=np.float64).reshape(-1)
    n0 = float(np.linalg.norm(v0))
    if n0 < 1e-12:
        return np.zeros_like(v0, dtype=np.float32), {"retention_ratio": 0.0, "sign_agreement": 0.0}
    v = v0 / n0

    H = np.asarray(pooled_acts, dtype=np.float64)
    if H.ndim == 2 and H.shape[0] >= 2:
        mu = H.mean(axis=0)
        Hc = H - mu[None, :]
        _, _, vt = np.linalg.svd(Hc, full_matrices=False)
        k = max(1, min(int(manifold_k), vt.shape[0]))
        U_eff = vt[:k].T  # [width, k]
        v_proj = U_eff @ (U_eff.T @ v)
        retention = float(np.linalg.norm(v_proj))
        if retention > 1e-6:
            v = v_proj
        mu_n = float(np.linalg.norm(mu))
        if mu_n > 1e-9:
            mu_u = mu / mu_n
            v = v - float(np.dot(v, mu_u)) * mu_u
    else:
        retention = 1.0

    if U_keep is not None and U_keep.size > 0:
        U_k = np.asarray(U_keep, dtype=np.float64)
        v = v - U_k @ (U_k.T @ v)

    nv = float(np.linalg.norm(v))
    if nv < 1e-9:
        return np.zeros_like(v0, dtype=np.float32), {"retention_ratio": round(retention, 4), "sign_agreement": 0.0}
    v = v / nv

    sign_agree = 1.0
    if sample_diffs is not None:
        D = np.asarray(sample_diffs, dtype=np.float64)
        if D.ndim == 2 and D.shape[0] > 0:
            dots = D @ v
            sign_agree = float(np.mean(dots > 0.0))

    return v.astype(np.float32), {
        "retention_ratio": round(retention, 4),
        "post_ortho_norm": round(nv, 4),
        "sign_agreement": round(sign_agree, 4),
    }


def fit_cast_condition_vector(
    pos_acts: np.ndarray,
    neg_acts: np.ndarray,
    *,
    lambdas: tuple[float, ...] = (1e-4, 1e-3, 1e-2, 0.05, 0.25, 1.0, 4.0),
    k_folds: int = 5,
    beta_min: float = 6.0,
    beta_max: float = 120.0,
) -> tuple[np.ndarray, float, float, dict[str, Any]]:
    """Fit a cross-validated CAST domain condition vector (arXiv:2409.05907) for Basalt `compute_cast_gate`.

    Basalt computes:
        cos_v = dot(x_ref, cond_vec) / sqrt(dot(x_ref, x_ref) + 1e-12)
        gate  = 1 / (1 + exp(-beta * (cos_v - tau)))

    Solves Woodbury ridge-LDA in FP64 on unit-normalized residual states `(Xp_hat, Xn_hat)`
    strictly via stratified k-fold cross-validation so `lambda`, `tau`, and `beta` are calibrated
    on out-of-fold cosines (preventing high-dimensional `d=6656` memorization).
    """
    Xp = np.asarray(pos_acts, dtype=np.float64)
    Xn = np.asarray(neg_acts, dtype=np.float64)
    if Xp.ndim != 2 or Xn.ndim != 2 or Xp.shape[1] != Xn.shape[1]:
        raise ValueError(f"Expected matching 2D [N, width] arrays, got {Xp.shape} vs {Xn.shape}")
    if Xp.shape[0] < 2 or Xn.shape[0] < 2:
        raise ValueError(f"Need >= 2 positive and >= 2 negative samples, got {Xp.shape[0]} and {Xn.shape[0]}")

    Xp_hat = Xp / np.maximum(np.linalg.norm(Xp, axis=1, keepdims=True), 1e-12)
    Xn_hat = Xn / np.maximum(np.linalg.norm(Xn, axis=1, keepdims=True), 1e-12)

    def _fit_woodbury(P: np.ndarray, N: np.ndarray, lam: float) -> np.ndarray:
        mu_p = P.mean(axis=0)
        mu_n = N.mean(axis=0)
        d_mu = mu_p - mu_n
        Xw = np.concatenate([P - mu_p[None, :], N - mu_n[None, :]], axis=0)
        n_tot = float(Xw.shape[0])
        _, s, vt = np.linalg.svd(Xw, full_matrices=False)
        s2_n = (s * s) / max(n_tot, 1.0)
        shrink = s2_n / (s2_n + float(lam))
        proj = vt.T @ (shrink * (vt @ d_mu))
        w = (d_mu - proj) / float(lam)
        nrm = float(np.linalg.norm(w))
        if nrm < 1e-12:
            dm_n = float(np.linalg.norm(d_mu))
            return d_mu / max(dm_n, 1e-12)
        return w / nrm

    def _roc_auc(pos_s: np.ndarray, neg_s: np.ndarray) -> float:
        diff = pos_s[:, None] - neg_s[None, :]
        return float(np.mean((diff > 0.0).astype(np.float64) + 0.5 * (diff == 0.0).astype(np.float64)))

    kf = max(2, min(int(k_folds), Xp_hat.shape[0], Xn_hat.shape[0]))
    p_folds = np.array_split(np.arange(Xp_hat.shape[0]), kf)
    n_folds = np.array_split(np.arange(Xn_hat.shape[0]), kf)

    best_key: tuple[float, float, float] = (-1.0, -1e9, -1.0)
    best_lam = float(lambdas[-1])
    best_oof_p = np.zeros(Xp_hat.shape[0], dtype=np.float64)
    best_oof_n = np.zeros(Xn_hat.shape[0], dtype=np.float64)

    for lam in lambdas:
        oof_p = np.empty(Xp_hat.shape[0], dtype=np.float64)
        oof_n = np.empty(Xn_hat.shape[0], dtype=np.float64)
        for fi in range(kf):
            p_val = p_folds[fi]
            n_val = n_folds[fi]
            p_tr = np.concatenate([p_folds[j] for j in range(kf) if j != fi])
            n_tr = np.concatenate([n_folds[j] for j in range(kf) if j != fi])
            c_fold = _fit_woodbury(Xp_hat[p_tr], Xn_hat[n_tr], float(lam))
            oof_p[p_val] = Xp_hat[p_val] @ c_fold
            oof_n[n_val] = Xn_hat[n_val] @ c_fold
        auc = _roc_auc(oof_p, oof_n)
        margin = float(np.median(oof_p) - np.median(oof_n))
        # Prefer highest OOF AUC, then widest OOF margin, then stronger regularization on exact ties.
        key = (round(auc, 6), round(margin, 6), float(lam))
        if key > best_key:
            best_key = key
            best_lam = float(lam)
            best_oof_p = oof_p
            best_oof_n = oof_n

    med_p = float(np.median(best_oof_p))
    med_n = float(np.median(best_oof_n))
    margin = med_p - med_n
    tau = 0.5 * (med_p + med_n)
    beta = float(np.clip(4.5 / max(margin, 0.02), beta_min, beta_max))

    def _sig(vals: np.ndarray) -> np.ndarray:
        z = np.clip(-beta * (vals - tau), -20.0, 20.0)
        return 1.0 / (1.0 + np.exp(z))

    oof_pos_g = _sig(best_oof_p)
    oof_neg_g = _sig(best_oof_n)
    cond_vec = _fit_woodbury(Xp_hat, Xn_hat, best_lam)

    diag = {
        "best_lambda": best_lam,
        "k_folds": kf,
        "oof_auc": round(_roc_auc(best_oof_p, best_oof_n), 4),
        "oof_pos_cos_med": round(med_p, 4),
        "oof_neg_cos_med": round(med_n, 4),
        "oof_margin": round(margin, 4),
        "tau": round(tau, 5),
        "beta": round(beta, 2),
        "oof_pos_gate_mean": round(float(oof_pos_g.mean()), 4),
        "oof_neg_gate_mean": round(float(oof_neg_g.mean()), 4),
        "oof_gate_separation": round(float(oof_pos_g.mean() - oof_neg_g.mean()), 4),
    }
    return cond_vec.astype(np.float32), float(tau), float(beta), diag


def _elias_gamma_bits(k: int) -> float:
    return float(2 * int(math.floor(math.log2(max(k, 0) + 1))) + 1)


def _log2_comb(n: int, k: int) -> float:
    if k <= 0 or k >= n:
        return 0.0
    return (math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)) / math.log(2.0)


def compute_mgst_v3_mdl_bits(
    mgst: dict[str, Any],
    *,
    d_eff: int = 64,
    n_ff: int = 19968,
    n_heads: int = 32,
    sigma_0: float = 0.05,
    sigma_g: float = 0.25,
    lambda_nuclear: float = 1.0,
) -> dict[str, Any]:
    """Kraft-valid prefix description length L(Theta) in bits for an MGST v2/v3 patch (arXiv:2509.22445).

    Measures exact incremental complexity over the frozen base model (empty patch = 0 bits),
    enforcing the Occam hierarchy: phase gate < sparse neuron/head < manifold CAA < rank-r LoReFT.
    """
    layers = mgst.get("layers", [])
    n_layers = int(mgst.get("n_layers", len(layers)))
    b_s = 16.0
    parts = {"header": 0.0, "proj": 0.0, "add": 0.0, "neurons": 0.0, "heads": 0.0, "cond": 0.0, "loreft": 0.0}
    active_layers = 0

    for ld in layers:
        layer_bits = 0.0
        for key_v, key_s in (("attn_proj", "attn_proj_scales"), ("mlp_proj", "mlp_proj_scales")):
            vecs = ld.get(key_v) or []
            scs = ld.get(key_s) or []
            kp = len(vecs)
            if kp > 0:
                dof = max(1.0, d_eff * kp - 0.5 * kp * (kp + 1))
                sn2 = float(sum(float(s) * float(s) for s in scs))
                bits = _elias_gamma_bits(kp) + kp * b_s + 0.5 * dof * math.log2(1.0 + sn2 / (kp * sigma_0 * sigma_0))
                parts["proj"] += bits
                layer_bits += bits
        for key_v, key_s in (("attn_add", "attn_add_scale"), ("mlp_add", "mlp_add_scale")):
            sc = float(ld.get(key_s, 0.0))
            v = ld.get(key_v)
            if v is not None and abs(sc) > 1e-9:
                norm2 = float(np.sum((np.asarray(v, dtype=np.float64) * sc) ** 2))
                bits = b_s + 0.5 * d_eff * math.log2(1.0 + norm2 / (d_eff * sigma_0 * sigma_0))
                parts["add"] += bits
                layer_bits += bits
        ne = ld.get("mlp_neurons") or []
        if ne:
            mn = len(ne)
            bits = _elias_gamma_bits(mn) + _log2_comb(max(n_ff, mn), mn)
            for _, g in ne:
                dg = float(g) - 1.0
                bits += 0.5 * math.log2(1.0 + (dg * dg) / (sigma_g * sigma_g)) + (1.0 if abs(float(g)) < 1e-9 else 0.0)
            parts["neurons"] += bits
            layer_bits += bits
        hg = ld.get("head_gains") or []
        if hg:
            mh = len(hg)
            bits = _elias_gamma_bits(mh) + _log2_comb(max(n_heads, mh), mh)
            for _, g in hg:
                dg = float(g) - 1.0
                bits += 0.5 * math.log2(1.0 + (dg * dg) / (sigma_g * sigma_g))
            parts["heads"] += bits
            layer_bits += bits
        for ck in ("attn_cond", "mlp_cond", "neuron_cond"):
            c = ld.get(ck)
            if c and (int(c.get("phase_mask", PHASE_ALL)) != PHASE_ALL or float(c.get("beta", 0.0)) > 0.0):
                bits = 12.0
                if float(c.get("beta", 0.0)) > 0.0 and c.get("vec") is not None:
                    bits += 2.0 * b_s + 0.5 * d_eff * math.log2(1.0 + 1.0 / (sigma_0 * sigma_0))
                parts["cond"] += bits
                layer_bits += bits
        for lk in ("attn_loreft", "mlp_loreft"):
            lr = ld.get(lk)
            if lr and int(lr.get("rank", 0)) > 0 and abs(float(lr.get("scale", 0.0))) > 1e-9:
                rk = int(lr["rank"])
                sc = float(lr["scale"])
                R_m = np.asarray(lr["R"], dtype=np.float64)
                W_m = np.asarray(lr["W"], dtype=np.float64)
                b_m = np.asarray(lr["b"], dtype=np.float64)
                diff_m = sc * (W_m - R_m)
                frob2 = float(np.sum(diff_m * diff_m))
                svals = np.linalg.svd(diff_m, compute_uv=False)
                nuc = float(np.sum(svals))
                stiefel_dof = max(1.0, rk * d_eff - 0.5 * rk * (rk + 1))
                bits = (
                    _elias_gamma_bits(rk)
                    + b_s
                    + 0.5 * stiefel_dof * math.log2(1.0 + (sc * sc) / (sigma_0 * sigma_0))
                    + 0.5 * (rk * d_eff) * math.log2(1.0 + frob2 / (rk * d_eff * sigma_0 * sigma_0))
                    + 0.5 * rk * math.log2(1.0 + float(np.sum((sc * b_m) ** 2)) / (rk * sigma_0 * sigma_0))
                    + lambda_nuclear * nuc
                )
                parts["loreft"] += bits
                layer_bits += bits
        if layer_bits > 0.0:
            active_layers += 1

    if active_layers > 0:
        parts["header"] = 11.0 + _elias_gamma_bits(active_layers) + _log2_comb(max(n_layers, active_layers), active_layers)
    total = sum(parts.values())
    return {
        "total_bits": round(total, 2),
        "active_layers": active_layers,
        "components": {k: round(v, 2) for k, v in parts.items()},
    }


def orthogonalize_projections(
    vectors: list[np.ndarray],
    scales: list[float],
    *,
    eps: float = 1e-6,
) -> tuple[list[np.ndarray], list[float]]:
    """Modified Gram-Schmidt orthogonalization preserving priority order.

    Drops collinear / near-zero residual vectors (< eps norm after orthogonalization)
    and clamps count to K_MAX_PROJ.
    """
    if len(vectors) != len(scales):
        raise ValueError("vectors and scales must have equal length")
    basis: list[np.ndarray] = []
    out_scales: list[float] = []
    for raw_v, sc in zip(vectors, scales):
        if abs(float(sc)) < 1e-9:
            continue
        v = np.asarray(raw_v, dtype=np.float64).copy()
        n0 = float(np.linalg.norm(v))
        if n0 < eps:
            continue
        v /= n0
        for q in basis:
            v -= float(np.dot(v, q)) * q
        n1 = float(np.linalg.norm(v))
        if n1 < 1e-3:
            # Vector lies inside existing removal subspace — skip to avoid redundant/noisy basis element
            continue
        v /= n1
        basis.append(v)
        out_scales.append(float(sc))
        if len(basis) >= K_MAX_PROJ:
            break
    return [q.astype(np.float32) for q in basis], out_scales


def write_mgst_v2(
    out_path: Path,
    *,
    n_layers: int,
    width: int,
    attn_proj: list[tuple[list[np.ndarray], list[float]]] | None = None,
    mlp_proj: list[tuple[list[np.ndarray], list[float]]] | None = None,
    attn_add: list[tuple[np.ndarray | None, float]] | None = None,
    mlp_add: list[tuple[np.ndarray | None, float]] | None = None,
    mlp_neurons: list[list[tuple[int, float]]] | None = None,
) -> dict[str, Any]:
    """Write MGST v2 file with multi-rank orthogonal projections, additive steering, and neuron edits.

    Binary layout (little-endian):
      Header (20 B): magic="MGST", version=2 (u32), n_layers (u32), width (u32), flags (u32)
      Per layer l in 0..n_layers-1:
        If FLAG_ATTN_PROJ: u32 k, f32[k] scales, f32[k * width] unit vectors
        If FLAG_MLP_PROJ:  u32 k, f32[k] scales, f32[k * width] unit vectors
        If FLAG_ATTN_ADD:  f32 scale, (if scale != 0: f32[width] vec)
        If FLAG_MLP_ADD:   f32 scale, (if scale != 0: f32[width] vec)
        If FLAG_MLP_NEURONS: u32 count, count * (u32 neuron_idx, f32 gain)
    """
    has_ap = attn_proj is not None and any(len(vs) > 0 for vs, _ in attn_proj)
    has_mp = mlp_proj is not None and any(len(vs) > 0 for vs, _ in mlp_proj)
    has_aa = attn_add is not None and any(v is not None and abs(s) > 0 for v, s in attn_add)
    has_ma = mlp_add is not None and any(v is not None and abs(s) > 0 for v, s in mlp_add)
    has_ne = mlp_neurons is not None and any(len(ed) > 0 for ed in mlp_neurons)

    flags = (
        (FLAG_ATTN_PROJ if has_ap else 0)
        | (FLAG_MLP_PROJ if has_mp else 0)
        | (FLAG_ATTN_ADD if has_aa else 0)
        | (FLAG_MLP_ADD if has_ma else 0)
        | (FLAG_MLP_NEURONS if has_ne else 0)
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    total_proj = 0
    total_add = 0
    total_neurons = 0

    with out_path.open("wb") as f:
        f.write(MGST_MAGIC)
        f.write(struct.pack("<IIII", 2, n_layers, width, flags))

        for l in range(n_layers):
            if has_ap:
                vecs, scs = orthogonalize_projections(*attn_proj[l]) if attn_proj is not None else ([], [])
                f.write(struct.pack("<I", len(vecs)))
                if vecs:
                    f.write(np.asarray(scs, dtype=np.float32).tobytes())
                    for v in vecs:
                        if v.shape != (width,):
                            raise ValueError(f"L{l} attn_proj shape {v.shape} != ({width},)")
                        f.write(v.astype(np.float32).tobytes())
                    total_proj += len(vecs)
            if has_mp:
                vecs, scs = orthogonalize_projections(*mlp_proj[l]) if mlp_proj is not None else ([], [])
                f.write(struct.pack("<I", len(vecs)))
                if vecs:
                    f.write(np.asarray(scs, dtype=np.float32).tobytes())
                    for v in vecs:
                        if v.shape != (width,):
                            raise ValueError(f"L{l} mlp_proj shape {v.shape} != ({width},)")
                        f.write(v.astype(np.float32).tobytes())
                    total_proj += len(vecs)
            if has_aa:
                vec, sc = attn_add[l] if attn_add is not None else (None, 0.0)
                if vec is None or abs(sc) < 1e-9:
                    f.write(struct.pack("<f", 0.0))
                else:
                    if vec.shape != (width,):
                        raise ValueError(f"L{l} attn_add shape {vec.shape} != ({width},)")
                    f.write(struct.pack("<f", float(sc)))
                    f.write(vec.astype(np.float32).tobytes())
                    total_add += 1
            if has_ma:
                vec, sc = mlp_add[l] if mlp_add is not None else (None, 0.0)
                if vec is None or abs(sc) < 1e-9:
                    f.write(struct.pack("<f", 0.0))
                else:
                    if vec.shape != (width,):
                        raise ValueError(f"L{l} mlp_add shape {vec.shape} != ({width},)")
                    f.write(struct.pack("<f", float(sc)))
                    f.write(vec.astype(np.float32).tobytes())
                    total_add += 1
            if has_ne:
                edits = mlp_neurons[l] if mlp_neurons is not None else []
                # Deduplicate by neuron_idx (last wins), sorted by idx
                dedup = sorted({int(idx): float(gain) for idx, gain in edits}.items())
                f.write(struct.pack("<I", len(dedup)))
                for idx, gain in dedup:
                    if idx < 0:
                        raise ValueError(f"Negative neuron index {idx} at layer {l}")
                    f.write(struct.pack("<If", idx, gain))
                total_neurons += len(dedup)

    return {
        "path": str(out_path),
        "version": 2,
        "flags": flags,
        "bytes": out_path.stat().st_size,
        "total_proj_vectors": total_proj,
        "total_add_sublayers": total_add,
        "total_neuron_edits": total_neurons,
    }


def write_mgst_v3(
    out_path: Path,
    *,
    n_layers: int,
    width: int,
    attn_proj: list[tuple[list[np.ndarray], list[float]]] | None = None,
    mlp_proj: list[tuple[list[np.ndarray], list[float]]] | None = None,
    attn_add: list[tuple[np.ndarray | None, float]] | None = None,
    mlp_add: list[tuple[np.ndarray | None, float]] | None = None,
    mlp_neurons: list[list[tuple[int, float]]] | None = None,
    head_gains: list[list[tuple[int, float]]] | None = None,
    attn_cond: list[dict[str, Any] | None] | None = None,
    mlp_cond: list[dict[str, Any] | None] | None = None,
    neuron_cond: list[dict[str, Any] | None] | None = None,
    attn_loreft: list[dict[str, Any] | None] | None = None,
    mlp_loreft: list[dict[str, Any] | None] | None = None,
) -> dict[str, Any]:
    """Write MGST v3 binary file (full superset of v2 + head gains + CAST phase/cond gating + rank-4 LoReFT)."""
    flags = 0
    if attn_proj is not None:
        flags |= FLAG_ATTN_PROJ
    if mlp_proj is not None:
        flags |= FLAG_MLP_PROJ
    if attn_add is not None:
        flags |= FLAG_ATTN_ADD
    if mlp_add is not None:
        flags |= FLAG_MLP_ADD
    if mlp_neurons is not None:
        flags |= FLAG_MLP_NEURONS
    if head_gains is not None:
        flags |= FLAG_HEAD_GAINS
    if attn_cond is not None:
        flags |= FLAG_ATTN_COND
    if mlp_cond is not None:
        flags |= FLAG_MLP_COND
    if neuron_cond is not None:
        flags |= FLAG_NEURON_COND
    if attn_loreft is not None:
        flags |= FLAG_ATTN_LOREFT
    if mlp_loreft is not None:
        flags |= FLAG_MLP_LOREFT

    out_path.parent.mkdir(parents=True, exist_ok=True)
    counts = {"proj": 0, "add": 0, "neurons": 0, "heads": 0, "cond": 0, "loreft": 0}

    def _unit(v: np.ndarray) -> np.ndarray:
        a = np.asarray(v, dtype=np.float64).reshape(-1)
        if a.shape[0] != width:
            raise ValueError(f"Vector width {a.shape[0]} != {width}")
        n = float(np.linalg.norm(a))
        return (a / n).astype("<f4") if n > 1e-8 else np.zeros(width, dtype="<f4")

    with out_path.open("wb") as f:
        f.write(MGST_MAGIC)
        f.write(struct.pack("<IIII", 3, n_layers, width, flags))
        for l in range(n_layers):
            if flags & FLAG_ATTN_PROJ:
                vecs, scs = orthogonalize_projections(*attn_proj[l]) if attn_proj and attn_proj[l] else ([], [])
                f.write(struct.pack("<I", len(vecs)))
                if vecs:
                    f.write(np.asarray(scs, dtype="<f4").tobytes())
                    for v in vecs:
                        f.write(np.asarray(v, dtype="<f4").tobytes())
                    counts["proj"] += len(vecs)
            if flags & FLAG_MLP_PROJ:
                vecs, scs = orthogonalize_projections(*mlp_proj[l]) if mlp_proj and mlp_proj[l] else ([], [])
                f.write(struct.pack("<I", len(vecs)))
                if vecs:
                    f.write(np.asarray(scs, dtype="<f4").tobytes())
                    for v in vecs:
                        f.write(np.asarray(v, dtype="<f4").tobytes())
                    counts["proj"] += len(vecs)
            if flags & FLAG_ATTN_ADD:
                v, sc = attn_add[l] if attn_add and attn_add[l] else (None, 0.0)
                if v is None or abs(float(sc)) < 1e-9:
                    f.write(struct.pack("<f", 0.0))
                else:
                    f.write(struct.pack("<f", float(sc)))
                    f.write(np.asarray(v, dtype="<f4").tobytes())
                    counts["add"] += 1
            if flags & FLAG_MLP_ADD:
                v, sc = mlp_add[l] if mlp_add and mlp_add[l] else (None, 0.0)
                if v is None or abs(float(sc)) < 1e-9:
                    f.write(struct.pack("<f", 0.0))
                else:
                    f.write(struct.pack("<f", float(sc)))
                    f.write(np.asarray(v, dtype="<f4").tobytes())
                    counts["add"] += 1
            if flags & FLAG_MLP_NEURONS:
                edits = mlp_neurons[l] if mlp_neurons and mlp_neurons[l] else []
                f.write(struct.pack("<I", len(edits)))
                for idx, g in edits:
                    f.write(struct.pack("<If", int(idx), float(g)))
                counts["neurons"] += len(edits)
            if flags & FLAG_HEAD_GAINS:
                hedits = head_gains[l] if head_gains and head_gains[l] else []
                f.write(struct.pack("<I", len(hedits)))
                for hi, hg in hedits:
                    f.write(struct.pack("<If", int(hi), float(hg)))
                counts["heads"] += len(hedits)
            for flag_bit, cond_arr in ((FLAG_ATTN_COND, attn_cond), (FLAG_MLP_COND, mlp_cond)):
                if flags & flag_bit:
                    c = cond_arr[l] if cond_arr and cond_arr[l] else None
                    pm = int(c.get("phase_mask", PHASE_ALL)) if c else PHASE_ALL
                    cm = int(c.get("cond_slot_mask", 0)) if c else 0
                    tau = float(c.get("tau", 0.0)) if c else 0.0
                    beta = float(c.get("beta", 0.0)) if (c and c.get("vec") is not None) else 0.0
                    f.write(struct.pack("<IIff", pm, cm, tau, beta))
                    if beta > 0.0:
                        f.write(_unit(c["vec"]).tobytes())
                        counts["cond"] += 1
            if flags & FLAG_NEURON_COND:
                c = neuron_cond[l] if neuron_cond and neuron_cond[l] else None
                pm = int(c.get("phase_mask", PHASE_ALL)) if c else PHASE_ALL
                tau = float(c.get("tau", 0.0)) if c else 0.0
                beta = float(c.get("beta", 0.0)) if (c and c.get("vec") is not None) else 0.0
                f.write(struct.pack("<Iff", pm, tau, beta))
                if beta > 0.0:
                    f.write(_unit(c["vec"]).tobytes())
                    counts["cond"] += 1
            for flag_bit, lr_arr in ((FLAG_ATTN_LOREFT, attn_loreft), (FLAG_MLP_LOREFT, mlp_loreft)):
                if flags & flag_bit:
                    lr = lr_arr[l] if lr_arr and lr_arr[l] else None
                    if not lr or int(lr.get("rank", 0)) <= 0 or abs(float(lr.get("scale", 0.0))) < 1e-9:
                        f.write(struct.pack("<If", 0, 0.0))
                    else:
                        rk = int(lr["rank"])
                        if rk > K_MAX_LOREFT_RANK:
                            raise ValueError(f"LoReFT rank {rk} > {K_MAX_LOREFT_RANK}")
                        sc = float(lr["scale"])
                        b = np.asarray(lr["b"], dtype="<f4").reshape(rk)
                        R = np.asarray(lr["R"], dtype="<f4").reshape(rk, width)
                        W = np.asarray(lr["W"], dtype="<f4").reshape(rk, width)
                        f.write(struct.pack("<If", rk, sc))
                        f.write(b.tobytes())
                        f.write(R.tobytes())
                        f.write(W.tobytes())
                        counts["loreft"] += 1
    return {
        "version": 3,
        "path": str(out_path),
        "n_layers": n_layers,
        "width": width,
        "flags": flags,
        "bytes": out_path.stat().st_size,
        **counts,
    }


def read_mgst_any(path: Path) -> dict[str, Any]:
    """Read MGST v1, v2, or v3 into a normalized dictionary."""
    with path.open("rb") as f:
        magic = f.read(4)
        if magic != MGST_MAGIC:
            raise ValueError(f"Bad MGST magic: {magic!r}")
        ver, n_layers, width, flags = struct.unpack("<IIII", f.read(16))
        if ver == 1:
            return read_mgst(path)
        if ver not in (2, 3):
            raise ValueError(f"Unsupported MGST version: {ver}")

        layers: list[dict[str, Any]] = []
        for _ in range(n_layers):
            entry: dict[str, Any] = {}
            if flags & FLAG_ATTN_PROJ:
                (k,) = struct.unpack("<I", f.read(4))
                scs = list(np.frombuffer(f.read(k * 4), dtype=np.float32)) if k else []
                vs = [np.frombuffer(f.read(width * 4), dtype=np.float32).copy() for _ in range(k)]
                entry["attn_proj"] = vs
                entry["attn_proj_scales"] = [float(s) for s in scs]
            if flags & FLAG_MLP_PROJ:
                (k,) = struct.unpack("<I", f.read(4))
                scs = list(np.frombuffer(f.read(k * 4), dtype=np.float32)) if k else []
                vs = [np.frombuffer(f.read(width * 4), dtype=np.float32).copy() for _ in range(k)]
                entry["mlp_proj"] = vs
                entry["mlp_proj_scales"] = [float(s) for s in scs]
            if flags & FLAG_ATTN_ADD:
                (sc,) = struct.unpack("<f", f.read(4))
                entry["attn_add_scale"] = float(sc)
                if sc != 0.0:
                    entry["attn_add"] = np.frombuffer(f.read(width * 4), dtype=np.float32).copy()
            if flags & FLAG_MLP_ADD:
                (sc,) = struct.unpack("<f", f.read(4))
                entry["mlp_add_scale"] = float(sc)
                if sc != 0.0:
                    entry["mlp_add"] = np.frombuffer(f.read(width * 4), dtype=np.float32).copy()
            if flags & FLAG_MLP_NEURONS:
                (cnt,) = struct.unpack("<I", f.read(4))
                edits = [struct.unpack("<If", f.read(8)) for _ in range(cnt)]
                entry["mlp_neurons"] = [(int(i), float(g)) for i, g in edits]
            if ver >= 3:
                if flags & FLAG_HEAD_GAINS:
                    (hcnt,) = struct.unpack("<I", f.read(4))
                    hedits = [struct.unpack("<If", f.read(8)) for _ in range(hcnt)]
                    entry["head_gains"] = [(int(i), float(g)) for i, g in hedits]
                for flag_bit, key in ((FLAG_ATTN_COND, "attn_cond"), (FLAG_MLP_COND, "mlp_cond")):
                    if flags & flag_bit:
                        pm, cm, tau, beta = struct.unpack("<IIff", f.read(16))
                        rec: dict[str, Any] = {"phase_mask": pm, "cond_slot_mask": cm, "tau": float(tau), "beta": float(beta)}
                        if beta > 0.0:
                            rec["vec"] = np.frombuffer(f.read(width * 4), dtype=np.float32).copy()
                        entry[key] = rec
                if flags & FLAG_NEURON_COND:
                    pm, tau, beta = struct.unpack("<Iff", f.read(12))
                    rec = {"phase_mask": pm, "tau": float(tau), "beta": float(beta)}
                    if beta > 0.0:
                        rec["vec"] = np.frombuffer(f.read(width * 4), dtype=np.float32).copy()
                    entry["neuron_cond"] = rec
                for flag_bit, key in ((FLAG_ATTN_LOREFT, "attn_loreft"), (FLAG_MLP_LOREFT, "mlp_loreft")):
                    if flags & flag_bit:
                        rk, sc = struct.unpack("<If", f.read(8))
                        if rk > 0:
                            b = np.frombuffer(f.read(rk * 4), dtype=np.float32).copy()
                            R = np.frombuffer(f.read(rk * width * 4), dtype=np.float32).reshape(rk, width).copy()
                            W = np.frombuffer(f.read(rk * width * 4), dtype=np.float32).reshape(rk, width).copy()
                            entry[key] = {"rank": int(rk), "scale": float(sc), "b": b, "R": R, "W": W}
                        else:
                            entry[key] = None
            layers.append(entry)
    return {"version": ver, "n_layers": n_layers, "width": width, "flags": flags, "layers": layers}


def extract_caa_directions(
    pos_acts: np.ndarray,
    neg_acts: np.ndarray,
    *,
    top_svd: bool = False,
) -> dict[str, Any]:
    """Extract per-layer contrastive steering directions (pos - neg) with SNR & stability metrics.

    Args:
        pos_acts: FP32 array [N_pos, n_layers, width]
        neg_acts: FP32 array [N_neg, n_layers, width]
        top_svd: If True and N_pos == N_neg, return the top-1 right singular vector of paired diffs
                 aligned with mean(pos - neg) instead of raw difference-in-means.
    """
    pos = np.asarray(pos_acts, dtype=np.float64)
    neg = np.asarray(neg_acts, dtype=np.float64)
    if pos.ndim != 3 or neg.ndim != 3 or pos.shape[1:] != neg.shape[1:]:
        raise ValueError(f"Expected [N, L, E] activation arrays with matching (L, E), got {pos.shape} vs {neg.shape}")
    n_pos, n_layers, width = pos.shape
    n_neg = neg.shape[0]
    if n_pos < 2 or n_neg < 2:
        raise ValueError("Need at least 2 positive and 2 negative examples to estimate stability/SNR")

    directions = np.zeros((n_layers, width), dtype=np.float32)
    raw_norms = np.zeros(n_layers, dtype=np.float32)
    snr = np.zeros(n_layers, dtype=np.float32)
    split_cos = np.zeros(n_layers, dtype=np.float32)

    for l in range(n_layers):
        mu_p = pos[:, l, :].mean(axis=0)
        mu_n = neg[:, l, :].mean(axis=0)
        diff = mu_p - mu_n
        dn = float(np.linalg.norm(diff))
        raw_norms[l] = dn
        if dn < 1e-9:
            continue

        if top_svd and n_pos == n_neg:
            paired = pos[:, l, :] - neg[:, l, :]
            _, _, vt = np.linalg.svd(paired, full_matrices=False)
            v = vt[0]
            if float(np.dot(v, diff)) < 0:
                v = -v
        else:
            v = diff / dn

        directions[l] = v.astype(np.float32)

        # Projection SNR: (mean_pos - mean_neg) / sqrt(0.5 * (var_pos + var_neg)) along v
        p_proj = pos[:, l, :] @ v
        n_proj = neg[:, l, :] @ v
        pooled_std = float(np.sqrt(0.5 * (p_proj.var(ddof=1) + n_proj.var(ddof=1)))) + 1e-12
        snr[l] = float((p_proj.mean() - n_proj.mean()) / pooled_std)

        # Even/odd split-half cosine stability
        d_even = pos[0::2, l, :].mean(axis=0) - neg[0::2, l, :].mean(axis=0)
        d_odd = pos[1::2, l, :].mean(axis=0) - neg[1::2, l, :].mean(axis=0)
        ne, no = float(np.linalg.norm(d_even)), float(np.linalg.norm(d_odd))
        split_cos[l] = float(np.dot(d_even, d_odd) / (ne * no + 1e-12)) if (ne > 1e-9 and no > 1e-9) else 0.0

    # Peak causal layers: high stability AND high SNR
    quality = snr * np.clip(split_cos, 0.0, 1.0)
    peak_layers = [int(i) for i in np.argsort(quality)[::-1][:10]]
    return {
        "directions": directions,
        "raw_norms": raw_norms,
        "snr": snr,
        "split_cos": split_cos,
        "peak_layers": peak_layers,
    }


def parse_neuron_spec(spec: str) -> tuple[int, int, float]:
    """Parse 'L38:14201=0.0' or '38:14201=0' -> (layer, neuron_idx, gain)."""
    left, eq, right = spec.partition("=")
    if not eq:
        raise ValueError(f"Expected L<layer>:<neuron>=<gain>, got {spec!r}")
    l_s, colon, n_s = left.partition(":")
    if not colon:
        raise ValueError(f"Expected L<layer>:<neuron>=<gain>, got {spec!r}")
    l_s = l_s.strip().lstrip("Ll")
    return int(l_s), int(n_s.strip()), float(right.strip())


def parse_layer_range(spec: str, n_layers: int) -> set[int]:
    """Parse '16-44' or 'all' or '12,18,24' into a set of valid layer indices."""
    s = spec.strip().lower()
    if s in ("", "all", "*"):
        return set(range(n_layers))
    out: set[int] = set()
    for part in s.split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-", 1)
            out.update(range(max(0, int(a)), min(n_layers, int(b) + 1)))
        else:
            idx = int(part)
            if 0 <= idx < n_layers:
                out.add(idx)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Compose MGST v2 multi-vector & surgical neuron rewiring files for Basalt")
    ap.add_argument("--out", required=True, type=Path, help="Output MGST v2 file path")
    ap.add_argument("--n-layers", type=int, default=52)
    ap.add_argument("--width", type=int, default=6656)
    ap.add_argument(
        "--base-mgst",
        action="append",
        default=[],
        help="Include an existing MGST v1/v2 file with optional scale: PATH[:SCALE] (repeatable)",
    )
    ap.add_argument(
        "--add-caa",
        action="append",
        default=[],
        help="Add CAA .npz file as additive boost or projection removal: PATH:add|proj:STRENGTH[:LAYERS]",
    )
    ap.add_argument(
        "--neuron",
        action="append",
        default=[],
        help="Surgical MLP neuron gain edit: L<layer>:<neuron>=<gain> (0.0=mute, 1.25=boost; repeatable)",
    )
    ap.add_argument(
        "--atlas-mute",
        action="append",
        default=[],
        help="Mute top-K neurons for a concept from a glimmer-scan atlas JSON: ATLAS.json:CONCEPT:TOP_K[:GAIN]",
    )
    args = ap.parse_args(argv)

    L, E = args.n_layers, args.width
    ap_vecs: list[list[np.ndarray]] = [[] for _ in range(L)]
    ap_scs: list[list[float]] = [[] for _ in range(L)]
    mp_vecs: list[list[np.ndarray]] = [[] for _ in range(L)]
    mp_scs: list[list[float]] = [[] for _ in range(L)]
    aa_vecs: list[np.ndarray | None] = [None for _ in range(L)]
    ma_vecs: list[np.ndarray | None] = [None for _ in range(L)]
    ne_list: list[list[tuple[int, float]]] = [[] for _ in range(L)]

    for item in args.base_mgst:
        p_s, sep, sc_s = item.rpartition(":")
        if sep and Path(p_s).exists():
            path, scale = Path(p_s), float(sc_s)
        else:
            path, scale = Path(item), 1.0
        m = read_mgst_any(path)
        if m["n_layers"] != L or m["width"] != E:
            raise ValueError(f"{path}: shape ({m['n_layers']},{m['width']}) != ({L},{E})")
        for l, ld in enumerate(m["layers"]):
            if m["version"] == 1:
                if "attn_proj" in ld and abs(ld["attn_s"] * scale) > 0:
                    ap_vecs[l].append(ld["attn_proj"])
                    ap_scs[l].append(ld["attn_s"] * scale)
                if "mlp_proj" in ld and abs(ld["mlp_s"] * scale) > 0:
                    mp_vecs[l].append(ld["mlp_proj"])
                    mp_scs[l].append(ld["mlp_s"] * scale)
                if "attn_add" in ld and abs(ld["attn_a"] * scale) > 0:
                    delta = ld["attn_add"] * np.float32(ld["attn_a"] * scale)
                    aa_vecs[l] = delta if aa_vecs[l] is None else (aa_vecs[l] + delta)
                if "mlp_add" in ld and abs(ld["mlp_a"] * scale) > 0:
                    delta = ld["mlp_add"] * np.float32(ld["mlp_a"] * scale)
                    ma_vecs[l] = delta if ma_vecs[l] is None else (ma_vecs[l] + delta)
            else:
                for v, s in zip(ld.get("attn_proj", []), ld.get("attn_proj_scales", [])):
                    if abs(s * scale) > 0:
                        ap_vecs[l].append(v)
                        ap_scs[l].append(s * scale)
                for v, s in zip(ld.get("mlp_proj", []), ld.get("mlp_proj_scales", [])):
                    if abs(s * scale) > 0:
                        mp_vecs[l].append(v)
                        mp_scs[l].append(s * scale)
                if "attn_add" in ld and abs(ld.get("attn_add_scale", 0.0) * scale) > 0:
                    delta = ld["attn_add"] * np.float32(ld["attn_add_scale"] * scale)
                    aa_vecs[l] = delta if aa_vecs[l] is None else (aa_vecs[l] + delta)
                if "mlp_add" in ld and abs(ld.get("mlp_add_scale", 0.0) * scale) > 0:
                    delta = ld["mlp_add"] * np.float32(ld["mlp_add_scale"] * scale)
                    ma_vecs[l] = delta if ma_vecs[l] is None else (ma_vecs[l] + delta)
                for n_idx, g in ld.get("mlp_neurons", []):
                    ne_list[l].append((n_idx, g))

    for spec in args.add_caa:
        parts = spec.split(":")
        if len(parts) < 3:
            raise ValueError(f"Expected PATH:add|proj:STRENGTH[:LAYERS], got {spec!r}")
        npz = np.load(Path(parts[0]))
        mode = parts[1].lower()
        strength = float(parts[2])
        layer_set = parse_layer_range(parts[3] if len(parts) > 3 else "all", L)
        dirs = npz["directions"].astype(np.float32)  # [L, E]
        for l in sorted(layer_set):
            v = dirs[l]
            if float(np.linalg.norm(v)) < 1e-6:
                continue
            if mode == "proj":
                ap_vecs[l].append(v)
                ap_scs[l].append(strength)
                mp_vecs[l].append(v)
                mp_scs[l].append(strength)
            elif mode == "add":
                delta = v * np.float32(strength)
                ma_vecs[l] = delta if ma_vecs[l] is None else (ma_vecs[l] + delta)
            else:
                raise ValueError(f"Unknown CAA mode {mode!r}; expected 'add' or 'proj'")

    for spec in args.neuron:
        l, n_idx, gain = parse_neuron_spec(spec)
        if not (0 <= l < L):
            raise ValueError(f"Layer {l} out of range 0..{L - 1}")
        ne_list[l].append((n_idx, gain))

    for spec in args.atlas_mute:
        parts = spec.split(":")
        if len(parts) < 3:
            raise ValueError(f"Expected ATLAS.json:CONCEPT:TOP_K[:GAIN], got {spec!r}")
        atlas = json.loads(Path(parts[0]).read_text(encoding="utf-8"))
        concept = parts[1]
        top_k = int(parts[2])
        gain = float(parts[3]) if len(parts) > 3 else 0.0
        items = atlas.get("concept_neurons", {}).get(concept, [])
        if not items:
            raise ValueError(f"Concept {concept!r} not found in {parts[0]}")
        for it in items[:top_k]:
            ne_list[int(it["layer"])].append((int(it["neuron"]), gain))

    summary = write_mgst_v2(
        args.out,
        n_layers=L,
        width=E,
        attn_proj=list(zip(ap_vecs, ap_scs)),
        mlp_proj=list(zip(mp_vecs, mp_scs)),
        attn_add=[(v, 1.0 if v is not None else 0.0) for v in aa_vecs],
        mlp_add=[(v, 1.0 if v is not None else 0.0) for v in ma_vecs],
        mlp_neurons=ne_list,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
