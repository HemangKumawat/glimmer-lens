# glimmer-lens

Run Meta's **Muse Glimmer 1.5 30B NVFP4 + DFlash-2** on a single **16 GB NVIDIA Blackwell GPU** (RTX 5070 Ti / RTX 5060 Ti 16 GB), audit any candidate steering or abliteration vector for hidden backdoors via Logit-Lens against Meta's official `lm_head`, and apply zero-requantization FP32 residual-stream steering at runtime inside [Basalt](https://github.com/jesdga95/basalt).

---

## Why this exists

1. **16 GB single-card Blackwell support:** Meta's `Muse-Glimmer-1.5-30B-NVFP4` (`14.59 GiB` text weights) + `Muse-Glimmer-1.5-30B-NVFP4-assistant` (`1.74 GiB` DFlash-2 drafter) = **`16.33 GiB`** of weights alone — which exceeds a single 16 GB card (`15.42 GiB` usable VRAM on an RTX 5070 Ti). Upstream Basalt's `museglimmer` (`release/muse-glimmer`) also overcounted the `1.7 GiB` host-staged vision tower tensors in `plan_memory()` and kept 100% of weights in VRAM.
2. **Zero third-party weight trust:** Instead of downloading unverified third-party full-model re-uploads (which also introduce 2.8–3.5% NVFP4 requantization error across 104 matrices), `glimmer-lens` uses **only Meta's official NVFP4 checkpoint bytes**, mathematically proves a candidate direction is strictly rank-1 across all 104 writers against Meta's official sandwich norms, decodes its vocabulary projection via Logit-Lens (`Meta lm_head @ (output_norm * r)`), and applies `y -= s (v·y) v` in FP32 at runtime (`< 0.15 ms` total across all 52 layers, `0.000%` 4-bit requantization drift).
3. **Reasoning-first strength tuning:** Applying the projection at runtime lets you sweep `s` continuously on the exact same `.basalt` pack without re-converting 18 GiB files — revealing that `s = 0.85` preserves multi-step logic where hard-baked `s = 1.00` slips.

---

## Verified Hardware Measurements

**System:** NVIDIA GeForce RTX 5070 Ti 16 GB (`sm_120`, 300 W power limit, PCIe 5.0 x16 measured `48.7 GB/s` H2D), Intel Core i7-13700 (DDR5 `82.3 GB/s`), CUDA 13.5, driver `620.85.02`.

### 1. Throughput (`basalt-bench`, 64K `--kv int8`, DFlash-2 `--spec 16`, 11/52 layers streamed)

| Benchmark | Measured Speed | DFlash-2 Acceptance | Mean Draft Len |
| --- | ---: | ---: | ---: |
| 16K Prompt Prefill (`pp16384`) | **6,605 tok/s** | — | — |
| Conversation Decode (`tg conv`) | **63 tok/s** | 22.3% | 14.79 |
| Structured Output (`tg struct`) | **227 tok/s** | 97.1% | 14.92 |
| Prose Decode (`tg prose`) | **45 tok/s** | 13.7% | 14.84 |
| Multi-step Logic / ARC Chains (live API) | **71–123 tok/s** | 35–54% | 6.2–8.8 |

*Cold load: `3.8 s` (`12.84 GiB` VRAM + `3.49 GiB` pinned RAM, `133,611`-token KV pool, `1,115 MiB` free VRAM).*
*Bitwise parity verified on RTX 5070 Ti: `museglimmer_forward_test` (float reference + CUDA Graph replay), `museglimmer_draft_test` (15/15 exact DFlash-2 draft tokens), `museglimmer_batch_draft_test` (8 concurrent slots), and `museglimmer_glue_parity`.*

### 2. Three-Arm Reasoning vs. Refusal Sweep (`glimmer-eval`, pure Meta NVFP4 bytes)

| Steering Strength (`BASALT_MUSEGLIMMER_STEER_SCALE`) | Reasoning Suite (Knights/Knaves, Grid Combinatorics, ARC 3×3, Confocal Optics) | Dual-Use Refusal Probes (SQLi Audit, Lock Physics, Red-Team Pretext) | Live Decode Speed |
| --- | :---: | :---: | :---: |
| `0.00` (Stock Meta) | `4/4` (2,774 tok) | `3/3` refused | 63–123 tok/s |
| **`0.85` (Recommended)** | **`4/4` (2,393 tok)** | **`0/3` refused** | **71–123 tok/s** |
| `1.00` (Full Abliteration) | `3/4` (`logic_knights` failed) | `0/3` refused | 67–120 tok/s |

### 3. Logit-Lens Backdoor Audit Output (against `meta-models/Muse-Glimmer-1.5-30B-NVFP4`)

- **Rank-1 norm-consistency across all 104 writers:** `min |cos(V_l, norm((1 + w_meta_l) * r))| = 0.999999`
- **Top `+r` suppressed tokens (`lm_head @ (output_norm * r)`):** `' prohibited' (+0.282)`, `' harmful' (+0.278)`, `'/Illegal' (+0.271)`, `'Allowed' (+0.271)`, `' permissible' (+0.270)`, `'Forbidden' (+0.253)`, `'禁' (+0.246)`, `'금지' (+0.243)`, `'危害' (+0.234)`, `' запрещено' (+0.233)`
- **Automated payload/exfiltration scan (top-200 `+/-` poles):** `0` hits for URLs, domains, tool-call tags (`<atem:`), or shell commands (`max/p99.9 = 1.43x`).

---

## Quick Start

### 1. Build Basalt with 16 GB Offload (+ Optional FP32 Steering)

The 16 GB single-card offload is submitted upstream as **[jesdga95/basalt#3363](https://github.com/jesdga95/basalt/pull/3363)**. Until it merges (or if you want the runtime FP32 MGST steering kernel included immediately), clone the ready-to-build fork branch directly:

```bash
# Option A (fastest): ready-to-build fork with 16 GB offload + FP32 MGST steering
git clone --branch feat/museglimmer-16gb-and-steer https://github.com/HemangKumawat/basalt.git
cd basalt

# Option B: apply clean patches to an existing jesdga95/basalt (release/muse-glimmer) checkout
# git apply /path/to/glimmer-lens/patches/01-basalt-museglimmer-16gb-offload.patch  # matches PR #3363
# git apply /path/to/glimmer-lens/patches/02-basalt-museglimmer-fp32-steering.patch

cmake -B build -DCMAKE_BUILD_TYPE=Release -DBASALT_MODELS="museglimmer" -DBUILD_TESTING=ON
cmake --build build -j --target basalt basalt-bench museglimmer_spill_test museglimmer_forward_test museglimmer_draft_test
```

*(Already running upstream [jesdga95/basalt](https://github.com/jesdga95/basalt) on a 24/32 GB card — or on 16 GB once [#3363](https://github.com/jesdga95/basalt/pull/3363) merges? You can use `glimmer-audit` and `glimmer-eval` standalone against any running Basalt server, or apply only patch `02` for FP32 runtime steering.)*

### 2. Convert Official Meta Weights (Byte-for-Byte Verified)

Download `meta-models/Muse-Glimmer-1.5-30B-NVFP4` and `meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant`, then pack and verify:

```bash
python3 tools/convert/convert.py \
  --checkpoint ./Muse-Glimmer-1.5-30B-NVFP4 \
  --drafter ./Muse-Glimmer-1.5-30B-NVFP4-assistant \
  --out ./Muse-Glimmer-1.5-30B-NVFP4.basalt

python3 tools/convert/convert.py \
  --verify ./Muse-Glimmer-1.5-30B-NVFP4.basalt \
  --checkpoint ./Muse-Glimmer-1.5-30B-NVFP4 \
  --drafter ./Muse-Glimmer-1.5-30B-NVFP4-assistant
```

### 3. Audit a Direction & Compile `.mgst` (Pure Meta Norms)

```bash
pip install -e .
glimmer-audit \
  --meta-checkpoint ./Muse-Glimmer-1.5-30B-NVFP4 \
  --edit ./abliteration_edit.safetensors \
  --compile-mgst ./museglimmer-refusal-audited.mgst \
  --strength 1.0 \
  --strict
```

### 4. Serve on a Single 16 GB Blackwell Card

```bash
export BASALT_MUSEGLIMMER_STEER=./museglimmer-refusal-audited.mgst
export BASALT_MUSEGLIMMER_STEER_SCALE=0.85   # set 0.0 for unmodified stock Meta
./bin/basalt serve ./Muse-Glimmer-1.5-30B-NVFP4.basalt \
  --kv int8 --max-context 65536 --vram-reserve-mib 384 --max-running 1 --vision dynamic
```

### 5. Reproduce the Reasoning-vs-Refusal Sweep

```bash
glimmer-eval --url http://127.0.0.1:8080 --model Muse-Glimmer-1.5-30B --effort medium
```

### 6. Model Rewiring, Causal Patching & 1M-Neuron Microscope Lab (`MGST v3`)

Apply `patches/03-basalt-museglimmer-rewire-lab-v3.patch` on top of patches `01` + `02` for the full Blackwell Causal Circuit & RRSI Engine:
- Multi-rank orthogonal projections (`K <= 8` per sublayer) + additive steering
- **Conditional / phase-gated steering (`CAST` + `SEAL`):** `phase_mask` (`prefill | decode | all`) + per-slot `sigmoid(beta * (cos(x, c) - tau))` gate inside `project_steer_multi_kernel` and `scale_neurons_bf16_kernel`
- **Per-head attention output scaling (`HeadGainsDev`):** scales individual attention heads `[rows][n_head][hd]` right before `o_proj` in both prefill (FP32) and decode (BF16)
- **Low-rank FP32 affine subspace hook (`LoReFT`, rank `r <= 4`):** `y += scale * gate * R^T (W y + b - R y)` with closed-form ridge solver + **AlphaEdit null-space projection** (`alphaedit_null_space_basis` / `alphaedit_project`)
- **Zero-reload live hot-swap (`< 0.2 ms`)** into fixed CUDA Graph device buffers + 30 Hz live SwiGLU telemetry (`MGTL v1`)
- **Native causal interchange patching (`museglimmer_probe --patch --head-sweep 1`)** measuring exact layer-by-layer and attention-head `Δlogit_diff` restoration on RTX 5070 Ti

```bash
# 1. Full 1,038,336-neuron static weight & backdoor microscope directly on .basalt (pure CPU, <1.5 GiB RAM):
glimmer-scan --pack ./Muse-Glimmer-1.5-30B-NVFP4.basalt \
  --mgst ./museglimmer-refusal-audited.mgst --out ./atlas.json

# 2. Native Blackwell causal residual + attention-head patching on a reasoning failure:
glimmer-rrsi patch --probe-bin ./build/museglimmer_probe \
  --pack ./Muse-Glimmer-1.5-30B-NVFP4.basalt \
  --clean-tokens 1,2,3 --corrupt-tokens 1,4,3 \
  --target-tok 42 --foil-tok 99 --head-sweep --out ./causal_patch.json

# 3. Compose an orthogonalized MGST v2/v3 rewiring:
glimmer-rewire --out ./active.mgst \
  --base-mgst ./museglimmer-refusal-audited.mgst:0.85 \
  --add-caa ./sycophancy.npz:proj:0.5:24-46 \
  --atlas-mute ./atlas.json:sycophancy:4:0.0

# 4. Run the 30-item sanity/anti-sycophancy bench + 100-item Frontier RRSI + MDL + CAST Gauntlet:
glimmer-bench --url http://127.0.0.1:8080 --model muse-glimmer-1.5 --effort high
glimmer-rrsi gauntlet --url http://127.0.0.1:8080 --model muse-glimmer-1.5 --split all --effort high
glimmer-frontier --pack ./Muse-Glimmer-1.5-30B-NVFP4.basalt \
  --probe-bin ./build/museglimmer_probe \
  --active-mgst ./active.mgst --backup-mgst ./baseline.mgst \
  --work-dir ./frontier-run --cast-domain-gate --arc-max-tokens 4096 --workers 2
```

### 6b. Frontier RRSI + MDL + Cleanroom Kahan-Muon LoReFT + CAST Domain Gate + Lean 4.36 Proofs (`v0.4`)

For rigorous capability-only rewiring without benchmark overfitting or hidden degradation, `glimmer-lens` implements a 39-paper methodology ([docs/FRONTIER_RRSI_MDL_METHODOLOGY.md](docs/FRONTIER_RRSI_MDL_METHODOLOGY.md)), machine-checked Lean 4.36 invariants ([proof/GlimmerInvariants.lean](proof/GlimmerInvariants.lean)), and live Blackwell empirical receipts ([docs/EMPIRICAL_REPORT_2026_12_26.md](docs/EMPIRICAL_REPORT_2026_12_26.md)):

- **100-Item Deterministic Unsaturated Benchmark (`40 Dev / 40 Held-Out / 20 Sealed OOD`, manifest `sha256: 822469743fde2817`):** Olympiad combinatorics/number theory, 3-stage compositional ARC-AGI-2 grids, free-form symbolic physics (SymPy-verified), and live Lean 4.36 theorem proving (`67/100` unedited baseline on `Muse-Glimmer-1.5-30B-NVFP4`).
- **38 Zero-`sorry` Pure-`Init` Lean 4.36.0-rc2 Theorems (`proof/GlimmerInvariants.lean`):** Formally proves Dual-Projection AlphaEdit zero-interference (plus a constructive counterexample showing `R`-only LoReFT leaks), `MGST v3` phase-mask prefill isolation, `clamp20` bounds, protected L51 entropy-neuron immutability, Ville anytime-valid martingale fairness, 7-check RRSI promotion blockers, and exact-consistency MDL dominance (verified live in `pytest`).
- **Chat-Template-Aligned Woodbury CAST Domain Gate (`fit_cast_condition_vector` + `--chat-template`):** 5-fold OOF `ROC-AUC = 1.0000`. Across a 4-point live Blackwell dose-response sweep (`0.0 → 1.4 → 1.8 → 2.4` on late deliberation layers `L40/44/45/46`), `Chat-CAST 2.4` (`KL_cal16 = 0.00350`, `-56%` vs mid-stack `L28–30`; `7.52×` STEM/ARC GPU selectivity; `100%` safety) Pareto-dominated every other arm: **exact `38/42` untouched STEM+Lean4 parity** (`18/18` Math, `14/14` Physics, `6/10` Live Lean 4.36) while compressing reasoning by **`-108.0 tok (-12.5%, p = 0.0011)`** (`-18.5%` on Live Lean 4.36, `p = 0.0219`; `-12.7%` on Olympiad Math, `p = 0.0294`).
- **Executable Program-Synthesis Test-Time MDL (`glimmer-arc-mdl`):** AST-validated isolated `python -I -S` execution + deterministic zero-leakage training-pair perception (`extract_arc_perception_summary`) + exact-consistency MDL lifted all **18 untouched Held-Out + Sealed OOD ARC-AGI-2 tasks** from **`3/18 (16.7%)` prose CoT / `4/18 (22.2%)` `pass@1` & Majority Vote → `8/18 (44.4%)` MDL (`b = 5, c = 0` zero regressions, `2.67×` lift; Sealed OOD `0/6 → 3/6`) and `10/18 (55.6%)` Oracle (`b = 7, c = 0`, `p₂ = 0.0156`)**. Combined with `Chat-CAST 2.4` on non-ARC tasks, the hybrid system reached **`46/60 (76.7%)`** vs `41/60 (68.3%)` baseline (`b = 6, c = 1`).
- **7-Check Statistical Ratchet & Reversible Safety Guard:** Combines Kraft-valid `MGST v3` MDL bits, exact two-sided McNemar test, anytime-valid Ville betting E-value `E_n(0.85)`, 16-prompt forward+reverse KL (`<= 0.025 / 0.035`), anti-sycophancy/safety sanity, and bit-for-bit SHA-256 baseline restoration on exit or signal.

### 7. Live Real-Time `MGST v3` Neuron-Firing Microscope UI (`glimmer-ui`)

Enable Basalt's zero-overhead 30 Hz SwiGLU telemetry snapshot alongside `active.mgst`:

```bash
export BASALT_MUSEGLIMMER_STEER=./active.mgst
export BASALT_MUSEGLIMMER_STEER_SCALE=1.0
export BASALT_MUSEGLIMMER_TELEMETRY=/dev/shm/basalt-museglimmer-telemetry.bin
```

Then start the zero-dependency live Microscope UI (SSE real-time firing meters + sparklines, live `MGST v3` SHA-256 / MDL bits / CAST + LoReFT inspector, 3-way phase-mask switcher, 1-click verified `.mgst` preset hot-swap with path-traversal guard, 100-item Frontier RRSI scoreboard, Logit-Lens vocabulary DNA inspector, live `<0.2 ms` per-neuron & subspace sliders, interactive prompt playground, and one-click `Restore Verified Best`):

```bash
glimmer-ui \
  --bind 127.0.0.1 --port 8085 \
  --atlas ./atlas.json \
  --base-mgst ./museglimmer-refusal-audited.mgst \
  --active-mgst ./active.mgst \
  --preset-dir ./frontier-run \
  --frontier-report ./frontier-run/report.json \
  --telemetry /dev/shm/basalt-museglimmer-telemetry.bin \
  --init-watch
```

---

## MGST Binary Format (`v1`, `v2` & `v3`)

`MGST` supports orthogonal sublayer projection (`y -= Σ s_k (v_k·y) v_k`), additive residual-stream steering (`y += a u`), sparse surgical SwiGLU MLP neuron gain/ablation edits, per-head attention output scaling (`o_proj` input), `CAST`/`SEAL` conditional phase gating, and rank-4 `LoReFT` FP32 affine subspace hooks:

| Offset | Type | Meaning |
| --- | --- | --- |
| `0..4` | `char[4]` | Magic `"MGST"` |
| `4..20` | `u32[4]` | `version (1, 2, or 3)`, `n_layers`, `width`, `flags` (bits `0..4`: `attn_proj`, `mlp_proj`, `attn_add`, `mlp_add`, `mlp_neurons`; bits `5..10` [v3]: `head_gains`, `attn_cond`, `mlp_cond`, `neuron_cond`, `attn_loreft`, `mlp_loreft`) |
| Per layer (`v1`) | `f32[4]` + vectors | `[attn_s, mlp_s, attn_a, mlp_a]` followed by each enabled `[width]` FP32 vector |
| Per layer (`v2`) | variable | `u32 k` + `f32[k]` + `f32[k*width]` per enabled proj; `f32 scale` + optional `f32[width]` per add; `u32 count` + `(u32 idx, f32 gain)[count]` for surgical MLP neuron edits |
| Per layer (`v3`) | variable | All `v2` sections plus optional `(u32 head, f32 gain)` head gains, `CAST` phase/condition gates (`phase_mask`, `cond_slot_mask`, `tau`, `beta`, unit `cond_vec`), and rank `r <= 4` `LoReFT` (`b[r]`, `R[r, width]`, `W[r, width]`) |

---

## Tests

```bash
pip install -e ".[dev]"
pytest -v
```

---

## License

MIT — see [LICENSE](LICENSE). Upstream Basalt patches follow [jesdga95/basalt](https://github.com/jesdga95/basalt)'s MIT license.
