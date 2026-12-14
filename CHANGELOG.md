# Changelog

Notable releases of `bp-engine` are indexed below.

## Unreleased

## [0.1.0] - 2026-12-14

### Added

- Binary prepared decoder `bp_engine::binary::Decoder` over borrowed `&fgraph::topology::TannerGraph` with structurally reusable `Workspace<L>` (`i8`, `i16`, `f32`), `SingleParity` check rules, open `CheckNode<L>` trait, and widened `softmetric::llr::Evidence<L>` accumulators across all four schedules (`Flooding`, `Layered`, `Shuffled`, `LayeredWindow`).
- Transactional `DecodeError::EmptySupport` detection on contradictory `±INFINITY` evidence and prevalidated flat-slab batch decoding (`decode_batch_into`, plus `decode_batch_par_into` under `parallel`).
- Generic non-binary decoder `bp_engine::nonbinary::Decoder<F: BinaryField>` over `&fgraph::topology::WeightedTannerGraph<F>`, algorithm-specific `Workspace<F>` (`SumProduct` WHT and `ExtendedMinSum`), standalone `CheckPlan<F>` / `CheckScratch`, and convenience functions `sum_product_check` and `extended_min_sum_check`.
- Standalone consumer example and `no_std` (`alloc`), `#![forbid(unsafe_code)]`, cross-target, and competitor benchmark infrastructure.

### Removed

- Duplicate internal graph (`src/graph`), scalar LLR (`src/llr`), and SIMD kernel (`src/kernel`) modules, now delegated to `fgraph = "=0.1.0"` and `softmetric = "=0.1.0"`.
