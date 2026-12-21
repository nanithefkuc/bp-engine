# Benchmarks

## How to Read These Results

- Host order: `Golden Cove / Willow Cove`. Each cell reports independent per-host medians, not paired ratios.
- Direction: lower latency (`µs/op`, `ms/op`) is better; higher throughput (`Melem/s`, `Kelem/s`) and speedup (`x`) are better.
- Native best tier: each host runs its runtime-dispatched `softmetric` kernel tier (`V3` on Golden Cove; `V4` on Willow Cove), compared against permissive competitors (`syndrome`, `ldpc-toolbox`, `aff3ct`) and `bp-engine` downgraded at runtime via `SIMD_BACKEND=scalar`.
- Element accounting: binary single-frame rows report graph edges per converged decode (`2,403 / duration`); non-binary rows report edge-iteration updates (`32 * 5 = 160 / duration`); batch scaling rows report edge-iteration updates across the 64-frame slab (`2,403 * 10 * 64 = 1,537,920 / duration`).
- Precision: three significant figures; refreshed single-thread `bp-engine` native cells are the median of three interleaved Criterion baseline medians (`20` samples, `300 ms` warm-up, `800 ms` measurement window); competitor and `SIMD_BACKEND=scalar` control cells are single runs at the same sampling settings; batch scaling cells are retained from the prior unpinned three-run capture (`batch-pub-1`..`batch-pub-3`, `500 ms` warm-up, `1500 ms` measurement window).

## Hosts & Provenance

| Host | CPU | Native Tier (`softmetric`) | OS | Rust | C++ Compiler | Pinned Core (Single-Thread) |
| --- | --- | --- | --- | --- | --- | --- |
| Golden Cove | Intel Core i7-12700K | `V3` (AVX2) | CachyOS, Linux 7.2.6-1-cachyos | 1.100.1 (20ddd0171 2026-11-25) | GCC 16.2.1 | CPU 8 (isolated) |
| Willow Cove | Intel Core i5-1135G7 | `V4` (AVX-512) | Arch Linux, Linux 7.2.7-arch1-1 | 1.100.1 (20ddd0171 2026-11-25) | GCC 16.2.1 | CPU 3 (isolated) |

| Setting | Value |
| --- | --- |
| Crate | `bp-engine` `0.1.0` (`fgf = "4.5.0"`, `fgraph = "0.1.0"`, `softmetric = "0.1.0"`, `rayon = "1.12.0"`; locked `softmetric` `0.1.1`), features `std,simd,simd512,parallel` |
| Harness | Standalone unpublished package `benches/compare/`, Criterion `0.8.2` |
| Build profile | `bench` (`lto = "thin"`, `codegen-units = 1`, no custom `RUSTFLAGS`; AFF3CT C++ bridge built with `-O3 -std=c++17`) |
| Single-thread execution | `RAYON_NUM_THREADS=1`, exclusive host benchmark lock, isolated core pin, ASLR disabled (`setarch -R`) |
| Batch execution | Exclusive host benchmark lock without core pinning (`--no-pin`) so Rayon worker pools span available cores |
| Sampling | Single-thread native `bp-engine`: `20` samples/case/run, `300 ms` warm-up, `800 ms` measurement window, `3` interleaved rounds; competitors & `SIMD_BACKEND=scalar`: `1` run at the same settings; batch scaling table: prior `3`-run unpinned capture (`500 ms` warm-up, `1500 ms` measurement) |
| Correctness gate | `verify_all()` confirms identical zero-codeword recovery and identical per-frame iteration counts across all competitors (`[3, 3, 3, 2]` OMS `i8`/`f32`, `[4, 6, 5, 3]` SPA flooding, `[3, 4, 3, 2]` SPA layered) plus Lab-STICC `GF(256)` convergence (`1` iteration, `8/8` checks) before timing |

### Permissive Competitors

| Library | Version / Pin | License | Entry Points Measured |
| --- | --- | --- | --- |
| `syndrome` | `0.6.1` | MIT | `QcLdpcDecoder::decode_layered_offset_min_sum_i8`, `QcLdpcDecoder::decode_layered_offset_min_sum` (`f32`) |
| `ldpc-toolbox` | `0.12.0` | MIT OR Apache-2.0 | `flooding::Decoder<Tanhf32>`, `horizontal_layered::Decoder<Tanhf32>` |
| `aff3ct` | `v4.8.0` (`0b10f5cc8931c4b8deacdeade303a6bc522260bf`) | MIT | Header-only `tools::Update_rule_OMS<int8_t/float>` & `tools::Update_rule_SPA<float>` driven in a standalone C++ CSR flooding/layered loop |

## Binary Wi-Fi 802.11n (`648×324`, `2,403` Edges)

Four deterministic high-SNR AWGN frames (`max_iterations = 15`, early termination with syndrome cadence `1`). `OMS` uses `beta = 0.25` in the real domain (`beta = 1`, `I8_SCALE = 4.0` for `i8`).

| Workload | `bp-engine` native (`µs/op`) | `bp-engine` scalar (`µs/op`) | Competitor (`µs/op`) | `bp-engine` (`Melem/s`) | Competitor (`Melem/s`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `OMS` (`i8` Layered) vs `syndrome` | 16.1 / 31.8 | 16.1 / 31.7 | 24.1 / 48.8 | 149 / 75.7 | 99.7 / 49.3 |
| `OMS` (`i8` Layered) vs `aff3ct` | 16.1 / 31.8 | 16.1 / 31.7 | 24.7 / 50.1 | 149 / 75.7 | 97.3 / 48.0 |
| `OMS` (`f32` Layered) vs `syndrome` | 22.1 / 40.0 | 22.1 / 39.7 | 11.8 / 22.5 | 109 / 60.1 | 204 / 107 |
| `OMS` (`f32` Layered) vs `aff3ct` | 22.1 / 40.0 | 22.1 / 39.7 | 17.3 / 32.3 | 109 / 60.1 | 139 / 74.5 |
| `SPA` (`f32` Flooding) vs `ldpc-toolbox` | 114 / 222 | 115 / 222 | 145 / 326 | 21.0 / 10.8 | 16.6 / 7.36 |
| `SPA` (`f32` Flooding) vs `aff3ct` | 114 / 222 | 115 / 222 | 132 / 311 | 21.0 / 10.8 | 18.1 / 7.71 |
| `SPA` (`f32` Layered) vs `ldpc-toolbox` | 79.8 / 144 | 79.9 / 144 | 77.8 / 193 | 30.1 / 16.7 | 30.9 / 12.5 |
| `SPA` (`f32` Layered) vs `aff3ct` | 79.8 / 144 | 79.9 / 144 | 83.9 / 204 | 30.1 / 16.7 | 28.7 / 11.8 |

Notes:
- Topology generality: `syndrome` is a quasi-cyclic block-lifting specialist exploiting uniform `Z = 27` contiguous lanes for vectorization (notice `f32` QC SIMD vs general sparse graphs), whereas `bp-engine`, `ldpc-toolbox`, and the AFF3CT CSR loop decode arbitrary unstructured `TannerGraph` topologies.
- `aff3ct` methodology: AFF3CT's SIMD `_inter` ONMS module rejects 8-bit fixed-point inputs, so the C++ bridge drives header-only `Update_rule_OMS<int8_t/float>` and `Update_rule_SPA<float>` directly in CSR flooding/layered loops matching AFF3CT's `.hxx` decoder structure (with `int16_t` posterior clamping to `[-127, 127]` for `int8_t`).
- Representation guarantees: `bp-engine`'s `f32` decoders maintain widened `f64` `Evidence<f32>` accumulators, canonical `±Llr::MAX` saturation, `-0.0` normalization, and `#![no_std]` pure-Rust `f64` transcendental series inside `#![forbid(unsafe_code)]`, whereas `aff3ct` and `ldpc-toolbox` accumulate directly in unchecked `f32` and delegate `SPA` transcendentals to platform `<cmath>`/`libm`.
- Flooding min-sum check updates delegate all check degrees to `softmetric::ops::min_sum_extrinsic`; layered `OMS` retains two-pass L1-resident fused loops below `FUSED_INT_MAX_DEG = 32` / `FUSED_F32_MAX_DEG = 16` and `flooding_f32` retains the inline `f64` polynomial `spa_f32_check` (falling back to `softmetric::ops::sum_product_extrinsic_scaled_with_scratch` for extreme magnitudes), so on Wi-Fi `648×324` (`deg = 7–8`) layered `OMS` and `SPA` match `SIMD_BACKEND=scalar`.

## Non-Binary `GF(256)` Lab-STICC (`16×8`, `32` Edges, 5 Fixed Iterations)

Self-baseline comparing runtime-dispatched native `softmetric` SIMD (`V3` / `V4`) against `SIMD_BACKEND=scalar` over `WeightedTannerGraph<Gf256Rs>` with `early_termination = false` (`160` edge-iteration updates per call).

| Rule | Schedule | Native SIMD (`ms/op`) | `SIMD_BACKEND=scalar` (`ms/op`) | Speedup | Native Throughput (`Kelem/s`) |
| --- | --- | ---: | ---: | ---: | ---: |
| `SumProduct` (`WHT`) | `Flooding` | 0.497 / 0.788 | 0.784 / 1.40 | 1.58x / 1.77x | 322 / 203 |
| `SumProduct` (`WHT`) | `Layered` | 0.517 / 0.808 | 0.714 / 1.25 | 1.38x / 1.54x | 309 / 198 |
| `ExtendedMinSum` (`retained=16`) | `Flooding` | 0.406 / 0.669 | 0.447 / 0.750 | 1.10x / 1.12x | 394 / 239 |
| `ExtendedMinSum` (`retained=16`) | `Layered` | 0.459 / 0.739 | 0.511 / 0.845 | 1.12x / 1.14x | 349 / 216 |

With prefix-suffix sparse Bubble-Check merging and `O(deg_v * q)` / incremental `O(q)` variable refresh removing the prior quadratic check and variable-refresh overhead, `softmetric` `GF(256)` SIMD kernels account for a larger share of total decode time across both `SumProduct` (`WHT`) and `ExtendedMinSum` (`retained = 16`).

## Frame-Axis Rayon Batch Scaling (`64` Wi-Fi `648×324` Frames, 10 Fixed Iterations)

Batched `OMS` (`i8`, `Layered`, `early_termination = false`) decoding `64` contiguous frames per call (`1,537,920` edge-iteration updates/op), executed unpinned under exclusive host lock so Rayon threads span physical cores (`decode_batch_into` vs `decode_batch_par_into`). Retained from the prior three-run unpinned capture.

| Mode | Threads | Latency (`ms/batch`) | Speedup vs `serial` | Throughput (`Melem/s`) |
| --- | ---: | ---: | ---: | ---: |
| `serial` | 1 | 3.32 / 5.25 | 1.00x / 1.00x | 463 / 293 |
| `parallel` | 1 | 3.37 / 5.22 | 0.986x / 1.01x | 457 / 295 |
| `parallel` | 2 | 1.75 / 2.61 | 1.90x / 2.01x | 879 / 588 |
| `parallel` | 4 | 0.858 / 1.89 | 3.87x / 2.77x | 1790 / 813 |
| `parallel` | 8 | 0.583 / 1.89 | 5.70x / 2.78x | 2640 / 814 |

Golden Cove scales cleanly across `8` performance threads (`2.64 Gelem/s`), while Willow Cove (`4` physical cores / `8` hardware threads) peaks at `4` physical threads (`0.813 Gelem/s`).
