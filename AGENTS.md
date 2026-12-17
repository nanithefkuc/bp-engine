# AGENTS.md — `bp-engine` Crate

Binary, q-ary, and optional continuous Gaussian-mixture belief propagation
decoders over `fgraph` Tanner graphs, backed by `softmetric` likelihood
representations and metric kernels and `fgf` binary extension fields.

---

## Build, Test, and Tooling

Run `just --list` for the crate's standalone workflow surface:

- `just doctor` — verify toolchain and optional test/coverage binaries.
- `just test [ARGS]` / `just test tiers` — run all tests under `--all-features`
  or iterate runtime SIMD degrade tiers (`v4`, `v3`, `v2`, `v1`, `scalar`).
- `just validate` — run `lint`, `doc`, `features`, `examples`, and `coverage`
  (`--fail-under-lines 95`). Individual checks also support `cross`, `package`,
  and `publish-dry`.

Core invariants enforced on the root crate: `#![no_std]` (`alloc`),
`#![forbid(unsafe_code)]`, `#![warn(missing_docs)]`, MSRV `1.93`, edition `2024`.

---

## Closed Public Module Layout

Keep `src/lib.rs` to module declarations, crate docs, and root re-exports:

| Module | Role | Public Surface |
| --- | --- | --- |
| `bp_engine` | Root types and errors | `DecodeError`, `Schedule`, `DecodeReport` |
| `bp_engine::binary` | Binary message passing | `Decoder`, `Workspace`, `CheckNode`, `SingleParity`, `SingleParityAlgorithm`, `OMS_BETA_I8`, `OMS_BETA_I16`, `OMS_BETA_F32`, `decode_batch_into`, `decode_batch_par_into` (`parallel`) |
| `bp_engine::nonbinary` | Generic `GF(2^m)` message passing (`F: BinaryField`) | `Decoder`, `Workspace`, `Algorithm`, `CheckPlan`, `CheckScratch`, `sum_product_check`, `extended_min_sum_check` |
| `bp_engine::continuous` | Feature-gated (`continuous`, implies `std`) real-valued Gaussian-mixture BP | `Decoder`, `Workspace`, `CheckNode`, `LinearPeriodicCheck`, `MixtureConfig`, `MixtureView`, `MixtureSlabView`, `CheckEnvelope`, `CheckScratch`, `CheckSlabViewMut`, `Gaussian`, `MAX_MIXTURE_COMPONENTS`, `MAX_PERIODIC_RADIUS`, `decode_batch_into`, `decode_batch_par_into` (`parallel`) |
| `bp_engine::internals` | Feature-gated (`internals`) test/bench inspection helpers | `naive_sum_product_check`, `naive_max_plus_check`, `check_messages`, `variable_messages` |

Do not duplicate graph construction, scalar LLR quantization, or SIMD kernels in
`bp-engine`: those belong in `fgraph` and `softmetric`.

---

## Error Classification (`DecodeError`)

`DecodeError` is `#[non_exhaustive]`, implements `core::error::Error`, and
chains `Metric(softmetric::MetricError)` via `source()`. Every variant must be
constructed in library code:

| Variant | Cause |
| --- | --- |
| `LengthMismatch { got, expected }` | Channel, output, batch, or check slice length differs from graph/batch geometry |
| `IncompatibleWorkspace { expected_variables, expected_edges, got_variables, got_edges }` | Reusable `Workspace` dimensions or max check degree cannot accommodate the decoder |
| `AlgorithmMismatch` | Non-binary `Workspace` or `CheckScratch` allocated for another `Algorithm` |
| `InvalidScheduleSpan` | `Schedule::LayeredWindow { span: 0 }` |
| `GeometryOverflow { rows, cols }` | Size product or field order overflows `usize`/`u32` |
| `ReserveFailed { bytes }` | Allocator rejected `try_reserve_exact` workspace reservation |
| `RetainedCountOutOfRange { retained, order }` | EMS `retained` outside `1..=order` |
| `ZeroCoefficient { edge }` | Non-binary edge weight is zero |
| `EmptySupport { variable }` | Contradictory `±INFINITY` binary evidence or zero-support q-ary variable posterior |
| `NumericalFailure { variable }` | Non-finite (`NaN`/`+∞`) log-likelihood in q-ary propagation or invalid continuous observations/weights/reduction state |
| `InvalidNoiseVariance` | Continuous AWGN variance is non-finite or non-positive (`<= 0`) |
| `InvalidMixtureConfig` | Continuous `MixtureConfig` parameters or `Workspace` config are out of valid bounds |
| `Metric(MetricError)` | Validation error forwarded from `softmetric` |

---

## Crate-Local Invariants

- **Index with `EdgeId::get()`, never `variable_edge_range`:** Edge arrays in
  both binary and non-binary decoders follow check-row CSR order
  (`check_edge_range(check)`). `variable_edges(variable)` yields `&[EdgeId]`
  whose raw `get() as usize` indexes `check_message`, `variable_message`, and
  weighted coefficients directly.
- **Widened binary evidence and transactional `EmptySupport`:** All 4 binary
  schedules maintain `softmetric::llr::Evidence<L>` accumulators so
  intermediate saturation never corrupts extrinsic exclusion. Contradictory
  `±INFINITY` support on any variable returns `Err(DecodeError::EmptySupport)`
  without mutating caller `out` slices.
- **Zero-copy q-ary check updates:** `nonbinary::Decoder` slices directly into
  check-contiguous ranges of `variable_message`, `check_message`, and flat
  `Elem<F>` multiplication tables; `CheckPlan` shares the exact same check
  update core, handles degree 0/1 explicitly, and leaves `QaryViewMut` valid
  on failure.
- **Continuous Gaussian-mixture BP (`continuous`):** Real-valued message passing
  is gated behind `continuous = ["std"]` so core binary/q-ary builds remain
  `#![no_std]`. Check messages use periodic-comb vs single-Gaussian (`FLAT_COMB_THRESHOLD`)
  branching and greedy Runnalls KL reduction to stay allocation-free during
  decode.
