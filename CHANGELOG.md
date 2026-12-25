# Changelog

Notable releases of `bp-engine` are indexed below.

## Unreleased

## [0.1.2] - 2026-12-25

### Changed

- Migrated waterfall tests (`tests/waterfall.rs`, `tests/nonbinary_waterfall.rs`),
  benchmarks (`benches/decode.rs`), and the competitor comparison harness
  (`benches/compare`) off local `SplitMix64` Gaussian generators onto
  `wchannel` `v0.2.1` (`BiAwgn`, frame-addressed CRN) per `U8`, relaxing
  `benches/compare`'s `softmetric` constraint to a caret floor (`0.1.1`).
- Precomputed flat variable-to-check edge maps for shuffled belief-propagation
  schedules across binary, non-binary, and continuous decoders to eliminate
  repeated CSR boundary binary searches during iterations.
  [#9](https://github.com/nanithefkuc/bp-engine/issues/9).

## [0.1.1] - 2026-12-21

### Added

- Opt-in `continuous` feature (`continuous = ["std"]`) adding
  `bp_engine::continuous` for parametric Gaussian-mixture belief propagation
  over real-valued `fgraph::topology::TannerGraph` constraints (`Flooding`,
  `Layered`, `Shuffled`, `LayeredWindow`), Runnalls KL moment-matching
  reduction, `LinearPeriodicCheck` (periodic mod-1 and `pinned_zero` checks),
  open `CheckNode` trait with explicit `check: u32` index for generalized
  lattice checks, preallocated zero-allocation `Workspace`, and serial/parallel
  batch helpers.
- Added unit error variants `DecodeError::InvalidNoiseVariance` and
  `DecodeError::InvalidMixtureConfig` preserving `Eq`.

### Changed

- Binary flooding check updates (`#3`) removed the fixed
  `SIMD_CHECK_THRESHOLD = 32`, `scalar_int_min_sum`, and `scalar_f32_min_sum`,
  delegating min-sum check updates at all degrees (and `SumProduct` on integer
  LLRs) directly to `softmetric::ops`; `layered_int` and `layered_f32` retain
  two-pass L1-resident fused loops (`FUSED_INT_MAX_DEG = 32`,
  `FUSED_F32_MAX_DEG = 16`), `flooding_f32` retains the inline `f64` polynomial
  `spa_f32_check` (falling back to
  `softmetric::ops::sum_product_extrinsic_scaled_with_scratch` for extreme
  magnitudes) because `softmetric` `0.1.1`'s `[0.02, 18.0]` `SPA` guard regressed
  short checks, and AoS gather/scatter striped batching is kept out of
  `decode_batch_into` pending an additive SoA workspace API.
- Non-binary Extended Min-Sum (`#4`) replaced quadratic per-target recomputation
  with forward/backward prefix-suffix sparse Bubble-Check merging (with inverse
  permutation lookup tables and linear frontier / max-heap selection), and
  non-binary variable refresh switched to `O(deg_v * q)` / incremental `O(q)`
  `f64` sum and `-inf` count tracking with extreme-magnitude drift recompute.
- Continuous Gaussian-mixture BP (`#5`) switched periodic wrapping to branchless
  `wrap_unit` / `wrap_period_inv`, precomputed edge reciprocals and squared
  weights in `LinearPeriodicCheck`, cached per-edge `(1 / period, -ln(period))`
  in `continuous::Workspace`, hoisted invariant `ln()` and reciprocal terms in
  `multiply_localized_with_check`, `multiply_localized_pair`, and
  `map_mode_estimate`, and switched `layered_iteration` neighbor traversal to
  `TannerGraph::check_neighbors`.
- Relaxed `fgf`, `fgraph`, `softmetric`, `rayon`, and `criterion` constraints
  in `Cargo.toml` to SemVer caret floors (`4.5.0`, `0.1.0`, `0.1.0`, `1.12.0`,
  `0.8`).

## [0.1.0] - 2026-12-14

### Added

- Binary prepared decoder `bp_engine::binary::Decoder` over borrowed `&fgraph::topology::TannerGraph` with structurally reusable `Workspace<L>` (`i8`, `i16`, `f32`), `SingleParity` check rules, open `CheckNode<L>` trait, and widened `softmetric::llr::Evidence<L>` accumulators across all four schedules (`Flooding`, `Layered`, `Shuffled`, `LayeredWindow`).
- Transactional `DecodeError::EmptySupport` detection on contradictory `±INFINITY` evidence and prevalidated flat-slab batch decoding (`decode_batch_into`, plus `decode_batch_par_into` under `parallel`).
- Generic non-binary decoder `bp_engine::nonbinary::Decoder<F: BinaryField>` over `&fgraph::topology::WeightedTannerGraph<F>`, algorithm-specific `Workspace<F>` (`SumProduct` WHT and `ExtendedMinSum`), standalone `CheckPlan<F>` / `CheckScratch`, and convenience functions `sum_product_check` and `extended_min_sum_check`.
- Standalone consumer example and `no_std` (`alloc`), `#![forbid(unsafe_code)]`, cross-target, and competitor benchmark infrastructure.

### Removed

- Duplicate internal graph (`src/graph`), scalar LLR (`src/llr`), and SIMD kernel (`src/kernel`) modules, now delegated to `fgraph = "=0.1.0"` and `softmetric = "=0.1.0"`.
