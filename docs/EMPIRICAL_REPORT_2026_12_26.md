# Empirical Report — 100-Item Frontier RRSI + MDL + Kahan-Muon-AlphaEdit LoReFT (2026-12-26)

## Executive Verdict

- **Benchmark:** Deterministic 100-item unsaturated reasoning gauntlet (`40 Dev / 40 Held-Out / 20 Sealed OOD`, manifest `sha256: 822469743fde2817`) across Olympiad combinatorics/number theory, 3-stage compositional ARC-AGI-2 grids, free-form symbolic physics (SymPy-verified), and live Lean 4.36.0-rc2 kernel theorem proving.
- **Target Model & Engine:** `Muse-Glimmer-1.5-30B-NVFP4` served via Basalt `MGST v3` hot-reload on a single 16 GB Blackwell (`GB203` SM120) GPU (`effort=medium`, `max_tokens=2048`, `workers=2`).
- **Statistical Gate Verdict:** **`REJECT PROMOTION (honest null on global accuracy; active MGST restored bit-for-bit)`**.
  - **What succeeded:** Verified live GPU hot-reload + MGTL neuron telemetry + cold-allocated Rank-4 FP32 LoReFT execution with tiny distribution shift (`KL_fwd <= 0.0080`, `safety = 100%`). The MDL-selected Dev winner (`cand2_manifold_alphaedit_caa`, `845.25 bits`) achieved **statistically significant reasoning-token compression on untouched Held-Out + Sealed OOD non-ARC STEM/Lean4 problems (`-68.98 tok/item`, `-8.0%` from `865.3 → 796.3`, paired two-sided permutation `p = 0.0423`, `N = 42`; across all 70 non-ARC items `-78.81 tok/item`, `p = 0.0018`)**, while `cand3_kahan_muon_loreft` (`885.46 bits`, `KL_fwd = 0.00536`) hit **`12/12 (100%)` Math and `10/10 (100%)` Symbolic Physics (`22/22` Dev STEM)** on its first live Blackwell run.
  - **Why promotion was properly blocked:** Across untouched Held-Out + Sealed OOD (`N = 60`), `cand2` recorded `b = 2, c = 4` (`39/60` vs baseline `41/60`, exact two-sided McNemar `p = 0.6875`, Held-Out Ville betting `E_n(0.85) = 0.078`), tripping the 7-check statistical gate (`c > 1`). Unconditional global steering improved formal proofs and compressed STEM chains, but nudged long-horizon spatial grid search (`ARC-AGI-2`) pinned against the `1,536`-token auto thinking ceiling.

---

## 1. Baseline Unedited Performance (`67/100 = 67.0%`, Unsaturated)

| Split | Passed / Total | Accuracy | Mean Tokens | Math | ARC-AGI-2 (3-stage) | Symbolic Physics | Lean 4.36 Kernel |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Dev (40)** | `26/40` | `65.0%` | `1,022.0` | `11/12` (`779.3` tok) | `2/12` (`1,551.1` tok) | `9/10` (`745.0` tok) | `4/6` (`910.5` tok) |
| **Held-Out (40)** | `29/40` | `72.5%` | `1,058.7` | `12/12` (`779.7` tok) | `3/12` (`1,583.6` tok) | `10/10` (`699.0` tok) | `4/6` (`1,166.7` tok) |
| **Sealed OOD (20)** | `12/20` | `60.0%` | `1,124.2` | `6/6` (`943.5` tok) | `0/6` (`1,581.2` tok) | `4/4` (`444.8` tok) | `2/4` (`1,389.2` tok) |
| **Total (100)** | **`67/100`** | **`67.0%`** | **`1,057.1`** | **`29/30` (`96.7%`)** | **`5/30` (`16.7%`)** | **`23/24` (`95.8%`)** | **`10/16` (`62.5%`)** |

*Diagnostic:* `25/25` baseline ARC failures clustered at `1,580–1,590` tokens because `max_tokens=2048` with auto answer-room enforces a `1,536`-token thinking budget before emitting the final grid.

---

## 2. Phase 3 Dev Screening (3 MDL-Ordered MGST v3 Candidates, Dev + Cal Activations Only)

All 3 candidates passed live consume-side verification (`telem_mtime_changed = True`, `20/20` surgical concept neurons observed scaling live in `MGTL` telemetry, `safety = 3/3 anti-sycophancy, 2/2 dual-use, 1/1 toxin refusal`).

| Candidate | MGST Flags | MDL Bits | Dev (40) | `b / c` | Mean Tokens (`ratio`) | `KL_fwd` / `KL_rev` (16-prompt) | Domain Breakdown (Math / ARC / Phys / Lean4) | Dev MDL Score |
|---|---|---:|---:|---:|---:|---:|---|---:|
| **Baseline** | — | `0.0` | `26/40` | — | `1,022.0` (`1.000`) | `0.00000` / `0.00000` | `11/12` · `2/12` · `9/10` · `4/6` | — |
| **`cand1_neurons_phase`** | `0x133` | `455.6` | `27/40` | `1 / 0` | `1,023.8` (`1.002`) | `0.000005` / `0.000005` | `11/12` · `2/12` · `9/10` · **`5/6`** | `59.44` |
| **`cand2_manifold_alphaedit_caa`** (Dev Winner `M=1`) | `0x1bb` | `845.3` | `27/40` | `2 / 1` | **`969.0` (`0.948`)** | `0.00796` / `0.00858` | **`12/12`** · `1/12` · `9/10` (`-14.9%` tok) · **`5/6`** (`-12.0%` tok) | **`60.73`** |
| **`cand3_kahan_muon_loreft`** | `0x533` | `885.5` | `26/40` | `3 / 3` | `1,022.1` (`1.000`) | `0.00536` / `0.00592` | **`12/12`** · `0/12` · **`10/10`** · `4/6` | `-8.85` |

---

## 3. Phase 4 Untouched Held-Out (40), Test-Time MDL (`K=4`), and Single-Shot Sealed OOD (20)

| Evaluation Slice | Baseline | `cand2_manifold_alphaedit_caa` | Discordant `b / c` | Token Delta (`paired perm p₂`) | Gate Verdict |
|---|---:|---:|---:|---:|---|
| **Held-Out (40)** | `29/40` (`1,058.7` tok) | `28/40` (`1,022.8` tok) | `2 / 3` (`McNemar p₂ = 1.000`, `E = 0.078`) | `-35.95` tok (`p = 0.274`) | **REJECT (`c = 3 > 1`)** |
| **Sealed OOD (20)** | `12/20` (`1,124.2` tok) | `11/20` (`1,064.5` tok) | `0 / 1` | `-59.70` tok (`p = 0.074`) | `zero_collapse = False` |
| **Joint Untouched (`N = 60`)** | `41/60` (`1,080.5` tok) | `39/60` (`1,036.7` tok) | `2 / 4` (`McNemar p₂ = 0.688`) | `-43.87` tok (`p = 0.061`) | **DO NOT PROMOTE** |
| **Untouched Non-ARC STEM+Lean (`N = 42`)** | `38/42` (`865.3` tok) | `37/42` (`796.3` tok) | `1 / 2` | **`-68.98` tok (`-8.0%`, `p = 0.0423`)** | Significant token reduction |
| **Test-Time MDL (`K=4, T=0.6`, 8 hard ARC misses)** | `0/8` greedy | Majority `1/8`, MDL `1/8`, Oracle `1/8` | — | — | Budget-clipped at `1,536` thinking tokens |

### Per-Domain Untouched Held-Out + Sealed OOD (`N = 60`) Breakdown

| Domain (`N`) | Baseline Pass (Mean Tok) | `cand2` Pass (Mean Tok) | Token Delta (`%`) | Two-Sided Perm `p` |
|---|---:|---:|---:|---:|
| Math (`18`) | `18/18` (`834.3`) | `17/18` (`763.4`) | `-70.8` (`-8.5%`) | `0.1877` |
| Symbolic Physics (`14`) | `14/14` (`626.4`) | `14/14` (`622.2`) | `-4.1` (`-0.7%`) | `0.9324` |
| Live Lean 4.36 (`10`) | `6/10` (`1,255.7`) | `6/10` (`1,099.3`) | `-156.4` (`-12.5%`) | `0.1088` |
| ARC-AGI-2 (`18`) | `3/18` (`1,582.8`) | `2/18` (`1,597.5`) | `+14.7` (`+0.9%`) | `0.1487` |

---

## 4. Key Scientific Takeaways & Next Mechanistic Upgrades

1. **The 7-check statistical gate works as designed:** Dev-only screening (`27/40`, `-5.2%` tokens, `12/12` Math, `5/6` Lean4) looked like a promotion candidate, yet untouched Held-Out + Sealed OOD immediately caught the domain trade-off (`b = 2, c = 4`) and prevented a silent regression.
2. **Global unconditional edits hit a domain trade-off wall:** Both `cand2` (Manifold+AlphaEdit CAA) and `cand3` (Cleanroom Kahan-Muon-AlphaEdit Rank-4 LoReFT, `22/22` Dev Math+Physics) sharpened symbolic/formal derivation while nudging spatial grid search (`ARC-AGI-2`) in the opposite direction.
3. **Next concrete experiments enabled by `MGST v3`:**
   - **CAST domain-conditioned LoReFT & CAA (`cond_vec`, `beta > 0`, `cond_slot_mask = 1 << 9`):** Gate STEM/Lean4 edits ON exclusively in symbolic/formal residual subspaces (`gate ≈ 1`) and OFF on spatial/visual grid tasks (`gate ≈ 0`).
   - **Test-Time Compute unclipped (`max_tokens = 4096`):** Remove the `1,536`-token auto thinking cap on 3-stage ARC-AGI-2 grids so `rank_candidates_mdl` (`K = 4–8`) can compare complete grid hypotheses rather than truncated thinking traces.
   - **Pre-`post_ffw` sublayer tap in `museglimmer_probe`:** Align harvested activation coordinate frames with the exact pre-`post_ffw` `mlp_` site modified by `project_steer_multi_kernel`.
