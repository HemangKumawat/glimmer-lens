# Upstream PR for `jesdga95/basalt` (Submitted as `#3363`)

- **Live PR:** https://github.com/jesdga95/basalt/pull/3363
- **Fork branch (PR):** https://github.com/HemangKumawat/basalt/tree/pr/museglimmer-16gb-offload
- **Fork branch (PR + FP32 steering):** https://github.com/HemangKumawat/basalt/tree/feat/museglimmer-16gb-and-steer

**Title:** `museglimmer: exclude vision weights from VRAM plan and add single-card 16 GB host-RAM offload`

**Branch:** `pr/museglimmer-16gb-offload` (base: `release/muse-glimmer` @ `668c46b`)

## Summary

Two clean changes that fix a VRAM accounting bug in `plan_memory()` and allow Muse Glimmer 1.5 30B NVFP4 + DFlash-2 (`16.33 GiB` weights) + `--vision dynamic` + long `--kv int8` context to run on a single 16 GB Blackwell card (RTX 5070 Ti / RTX 5060 Ti 16 GB) while leaving 24/32 GB cards completely untouched:

1. **Fix host-staged vision weight overcount (`a9bc3ba`):** `plan_memory()` summed every tensor in `pack.tensors` except `dflash.*`, accidentally counting the `v.*` vision tower (~1.7 GiB, staged in page-locked host RAM by `vis_.stage()`) as card VRAM weights. Skipping `v.*` aligns `plan_memory()` with actual card allocations.
2. **Single-card 16 GB host-RAM offload (`3dbff33`):**
   - Packs each layer's five NVFP4 projection matrices into one 4 KiB-aligned slab (`SpillLayout`), reclaiming ~186 MiB of per-matrix 2 MiB `cudaMalloc` rounding on resident layers and letting spilled layers transfer in a single `cudaMemcpyAsync`.
   - When `full_w + non_weight <= card_free` (24/32 GB cards), **zero** host buffers or staging slots are allocated — behavior is identical to upstream.
   - When a single card is short of room:
     - Moves `token_embd.weight` (`721 MiB`) to zero-copy mapped page-locked RAM (`cudaHostAllocMapped` + `cudaHostGetDevicePointer`). Since `embed_kernel` performs plain global loads on 1–16 decode rows per window, all callers (`session_forward.cpp`, `prompt.cpp`, `batch_draft.cpp`) and CUDA Graph capture work unchanged.
     - Streams only the minimum overflow layers through a 2-slot double-buffered VRAM staging ring (`2 × 260 MiB`) interleaved evenly across the 52 layers (`interleaved_spill_order`) so PCIe DMA overlaps concurrently with resident-layer compute inside a single fork/join CUDA Graph.
     - Disables concurrent `beside` prefill (`prefill_window_rows() == 0`) while spilling so prefill and decode never race on the staging slots (matching `cut().split()`).
     - Enforces a 2 GiB host-RAM floor (and respects `resident_budget`) in both `plan()` and `plan_memory()`.
   - Adds CPU unit tests (`tests/models/museglimmer/spill_test.cpp`, registered as `museglimmer_spill`) and updates `docs/models/museglimmer.md`.

## Verification

- **Build & CI checks (Linux x64, CUDA 13.5, GCC 16.2.1, `-DWERROR=ON`):**
  - `tools/check_file_lines.py`: pass (`model.cpp` 657 lines, `spill.cpp` 279 lines, `spill.hpp` 43 lines)
  - `tools/check_pdl_order.py`: pass (0 findings)
  - `tools/check_model_layering.py`: pass
  - `tools/check_isa_isolation.py`: pass (0 AVX-512 leaks)
  - `tools/check_stderr_logging.sh`: pass
  - `tools/check_platform_boundary.sh`: pass
  - `tools/check_cu_includes.sh`: pass
- **Tests (RTX 5070 Ti 16 GB, `sm_120`, driver `620.85.02`, Meta official `Muse-Glimmer-1.5-30B-NVFP4.basalt` verified 2,931/2,931 tensors byte-identical):**
  - `museglimmer_adapter_test`: `all ok`
  - `museglimmer_spill_test`: `all ok`
  - `museglimmer_glue_parity`: `ok`
  - `museglimmer_forward_test`: `all ok` (exact float-reference tokens + bitwise-identical CUDA Graph replay)
  - `museglimmer_draft_test`: `all ok` (15/15 exact DFlash-2 draft tokens, max conf diff `0.009646`, bitwise match across 2 sessions)
  - `museglimmer_batch_draft_test`: `all ok` (8 slots, 22/52 layers spilled, bitwise match)

## Benchmark (Single RTX 5070 Ti 16 GB, 300 W, PCIe 5.0 x16 @ 48.7 GB/s H2D)

`basalt-bench --model Muse-Glimmer-1.5-30B-NVFP4.basalt --kv int8 --max-context 65536 --vram-reserve-mib 256 --spec 16 --seed 1`
(`12.84 GiB` VRAM + `3.49 GiB` pinned RAM, `11/52` layers streamed, `133,611`-token KV pool, `1,115 MiB` free VRAM):

| test | t/s | accept % | draft len |
| --- | ---: | ---: | ---: |
| `pp16384` | 6,605 | — | — |
| `tg conv` | 63 | 22.3 | 14.79 |
| `tg struct` | 227 | 97.1 | 14.92 |
| `tg prose` | 45 | 13.7 | 14.84 |
