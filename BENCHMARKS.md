# Benchmarks

## How to Read These Results

- Host order: `Golden Cove / Willow Cove`. Each cell reports independent per-host medians, not paired ratios.
- Direction: lower latency (`µs/op`, `ms/op`) is better; higher throughput (`Melem/s`, `Kelem/s`) and speedup (`x`) are better.
- Native best tier: each host runs its runtime-dispatched `softmetric` kernel tier (`V3` on Golden Cove; `V4` on Willow Cove), compared against permissive competitors (`syndrome`, `ldpc-toolbox`, `aff3ct`) and `bp-engine` downgraded at runtime via `SIMD_BACKEND=scalar`.
- Element accounting: binary single-frame rows report graph edges per converged decode (`2,403 / duration`); non-binary rows report edge-iteration updates (`32 * 5 = 160 / duration`); batch scaling rows report edge-iteration updates across the 64-frame slab (`2,403 * 10 * 64 = 1,537,920 / duration`).
- Precision: three significant figures, aggregated as the median of three independent Criterion baseline medians (`pub-1`..`pub-3`, `scalar-pub-1`..`scalar-pub-3`, and `batch-pub-1`..`batch-pub-3`).

## Hosts & Provenance

| Host | CPU | Native Tier (`softmetric`) | OS | Rust | C++ Compiler | Pinned Core (Single-Thread) |
| --- | --- | --- | --- | --- | --- | --- |
| Golden Cove | Intel Core i7-12700K | `V3` (AVX2) | CachyOS, Linux 7.2.6-1-cachyos | 1.100.1 (20ddd0171 2026-11-25) | GCC 16.2.1 | CPU 8 (isolated) |
| Willow Cove | Intel Core i5-1135G7 | `V4` (AVX-512) | Arch Linux, Linux 7.2.7-arch1-1 | 1.100.1 (20ddd0171 2026-11-25) | GCC 16.2.1 | CPU 3 (isolated) |

| Setting | Value |
| --- | --- |
| Crate | `bp-engine` `0.1.0` (`fgf = "=4.5.0"`, `fgraph = "=0.1.0"`, `softmetric = "=0.1.0"`, `rayon = "1.12.0"`), features `std,simd,simd512,parallel` |
| Harness | Standalone unpublished package `benches/compare/`, Criterion `0.8.2` |
| Build profile | `bench` (`lto = "thin"`, `codegen-units = 1`, no custom `RUSTFLAGS`; AFF3CT C++ bridge built with `-O3 -std=c++17`) |
| Single-thread execution | `RAYON_NUM_THREADS=1`, exclusive host benchmark lock, isolated core pin, ASLR disabled (`setarch -R`) |
| Batch execution | Exclusive host benchmark lock without core pinning (`--no-pin`) so Rayon worker pools span available cores |
| Sampling | `20` samples/case/run, `500 ms` warm-up, `1500 ms` measurement window, `3` runs (`pub-1`..`pub-3` / `batch-pub-1`..`batch-pub-3`) |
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
| `OMS` (`i8` Layered) vs `syndrome` | 16.0 / 31.7 | 15.9 / 31.7 | 23.9 / 48.7 | 150 / 75.7 | 100 / 49.4 |
| `OMS` (`i8` Layered) vs `aff3ct` | 16.0 / 31.7 | 15.9 / 31.7 | 24.6 / 49.9 | 150 / 75.7 | 97.7 / 48.1 |
| `OMS` (`f32` Layered) vs `syndrome` | 22.1 / 40.2 | 22.2 / 40.0 | 12.2 / 22.8 | 109 / 59.8 | 196 / 106 |
| `OMS` (`f32` Layered) vs `aff3ct` | 22.1 / 40.2 | 22.2 / 40.0 | 17.5 / 32.8 | 109 / 59.8 | 137 / 73.3 |
| `SPA` (`f32` Flooding) vs `ldpc-toolbox` | 114 / 221 | 114 / 221 | 144 / 326 | 21.1 / 10.9 | 16.6 / 7.37 |
| `SPA` (`f32` Flooding) vs `aff3ct` | 114 / 221 | 114 / 221 | 131 / 312 | 21.1 / 10.9 | 18.3 / 7.71 |
| `SPA` (`f32` Layered) vs `ldpc-toolbox` | 79.7 / 144 | 79.7 / 144 | 77.8 / 193 | 30.1 / 16.7 | 30.9 / 12.5 |
| `SPA` (`f32` Layered) vs `aff3ct` | 79.7 / 144 | 79.7 / 144 | 84.2 / 204 | 30.1 / 16.7 | 28.5 / 11.8 |

Notes:
- Topology generality: `syndrome` is a quasi-cyclic block-lifting specialist exploiting uniform `Z = 27` contiguous lanes for vectorization (notice `f32` QC SIMD vs general sparse graphs), whereas `bp-engine`, `ldpc-toolbox`, and the AFF3CT CSR loop decode arbitrary unstructured `TannerGraph` topologies.
- `aff3ct` methodology: AFF3CT's SIMD `_inter` ONMS module rejects 8-bit fixed-point inputs, so the C++ bridge drives header-only `Update_rule_OMS<int8_t/float>` and `Update_rule_SPA<float>` directly in CSR flooding/layered loops matching AFF3CT's `.hxx` decoder structure (with `int16_t` posterior clamping to `[-127, 127]` for `int8_t`).
- Representation guarantees: `bp-engine`'s `f32` decoders maintain widened `f64` `Evidence<f32>` accumulators, canonical `±Llr::MAX` saturation, `-0.0` normalization, and `#![no_std]` pure-Rust `f64` transcendental series inside `#![forbid(unsafe_code)]`, whereas `aff3ct` and `ldpc-toolbox` accumulate directly in unchecked `f32` and delegate `SPA` transcendentals to platform `<cmath>`/`libm`.
- On check degrees `< 32` (`7–8` here), `bp-engine` keeps `OMS` on the scalar branchless path, matching `SIMD_BACKEND=scalar`; `softmetric` SIMD check kernels activate at degree `>= 32`.

## Non-Binary `GF(256)` Lab-STICC (`16×8`, `32` Edges, 5 Fixed Iterations)

Self-baseline comparing runtime-dispatched native `softmetric` SIMD (`V3` / `V4`) against `SIMD_BACKEND=scalar` over `WeightedTannerGraph<Gf256Rs>` with `early_termination = false` (`160` edge-iteration updates per call).

| Rule | Schedule | Native SIMD (`ms/op`) | `SIMD_BACKEND=scalar` (`ms/op`) | Speedup | Native Throughput (`Kelem/s`) |
| --- | --- | ---: | ---: | ---: | ---: |
| `SumProduct` (`WHT`) | `Flooding` | 0.766 / 1.39 | 0.799 / 1.46 | 1.04x / 1.05x | 209 / 115 |
| `SumProduct` (`WHT`) | `Layered` | 0.633 / 1.12 | 0.663 / 1.19 | 1.05x / 1.07x | 253 / 143 |
| `ExtendedMinSum` (`retained=16`) | `Flooding` | 1.22 / 2.07 | 1.22 / 2.08 | 1.00x / 1.01x | 131 / 77.5 |
| `ExtendedMinSum` (`retained=16`) | `Layered` | 1.25 / 2.10 | 1.25 / 2.11 | 0.999x / 1.00x | 128 / 76.1 |

In `Lab-STICC`, check degree is only `4`, so `SumProduct` shows modest `256`-symbol `WHT` SIMD gains per message while scalar check-accumulation loops remain small-degree; `ExtendedMinSum { retained: 16 }` is dominated by scalar truncated bubble-sort candidate merging.

## Frame-Axis Rayon Batch Scaling (`64` Wi-Fi `648×324` Frames, 10 Fixed Iterations)

Batched `OMS` (`i8`, `Layered`, `early_termination = false`) decoding `64` contiguous frames per call (`1,537,920` edge-iteration updates/op), executed unpinned under exclusive host lock so Rayon threads span physical cores (`decode_batch_into` vs `decode_batch_par_into`).

| Mode | Threads | Latency (`ms/batch`) | Speedup vs `serial` | Throughput (`Melem/s`) |
| --- | ---: | ---: | ---: | ---: |
| `serial` | 1 | 3.32 / 5.25 | 1.00x / 1.00x | 463 / 293 |
| `parallel` | 1 | 3.37 / 5.22 | 0.986x / 1.01x | 457 / 295 |
| `parallel` | 2 | 1.75 / 2.61 | 1.90x / 2.01x | 879 / 588 |
| `parallel` | 4 | 0.858 / 1.89 | 3.87x / 2.77x | 1790 / 813 |
| `parallel` | 8 | 0.583 / 1.89 | 5.70x / 2.78x | 2640 / 814 |

Golden Cove scales cleanly across `8` performance threads (`2.64 Gelem/s`), while Willow Cove (`4` physical cores / `8` hardware threads) peaks at `4` physical threads (`0.813 Gelem/s`).
