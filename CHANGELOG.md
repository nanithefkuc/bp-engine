# Changelog

All notable changes to this crate are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project aims
to adhere to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Crate scaffold: manifest, lint posture (kernel-owner: `warn(unsafe_code)`,
  `deny(unsafe_op_in_unsafe_fn)`), the scope-boundary identity, and the
  hand-rolled `DecodeError` model.
- Dependency wiring: `fgf` (GF(2^m) arithmetic), `sgraph` (Tanner-graph
  topology), and `simdispatch` (SIMD backend selection), all pinned by revision;
  `rayon` optional and off.
- Resident two-CSR message graphs built transactionally from `sgraph`
  generators and explicit parity-check matrices.
- Saturating `i8`, `i16`, and `f32` LLR representations with fixed-point
  channel quantizers and known-bit sentinels.
- Allocation-free flooding decoder with sum-product, normalized, offset, and
  self-corrected min-sum single-parity updates and syndrome termination.
- Row-layered, shuffled, and sliding-window schedules with in-place posterior
  updates and allocation-free reusable state.
- Frozen uniform and quasi-uniform `i8`/`i16` quantization policies, including
  representation-specific OMS offsets and executable inter-representation
  fixtures.
- Runtime-dispatched `i8` message kernels for x86 SSE2/SSE4.1/AVX2, AArch64
  NEON, and WebAssembly `simd128`, with aligned neutral-padded storage and a
  scalar fallback.
- Measured scalar/SIMD cutoffs, a packed compressed-check state, a flooding
  general-CSR default, and configurable every-other-iteration syndrome checks,
  with compiled A/B twins and recorded crossover benchmarks.
- Ordered frame-batch decoding with transactional input validation and
  independent resident decoder states; the default path is serial and the
  optional `parallel` feature distributes frames through Rayon.
- Separate non-binary decoding over `sgraph::Weighted<F>` with length-`q`
  log-reliability messages, WHT-domain sum-product, Extended Min-Sum
  truncation, reusable allocation-free schedule state, and a published GF(256)
  waterfall fixture.
