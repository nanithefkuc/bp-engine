# AGENTS.md

Working rules for `bp-engine`: the operational summary of how the crate is
built, tested, and extended.

## What this crate is

`bp-engine` is the shared belief-propagation decoding engine for Tanner-graph
codes. It owns the resident message graph (edge-indexed forward and inverse
adjacency carrying a mutable per-edge message), the message-passing schedules
(flooding, layered, shuffled), the variable- and check-node update rules
(sum-product, normalized/offset/self-corrected min-sum), and the SIMD kernels
over its LLR/message-buffer layout.

Copy this scope boundary verbatim; it decides every borderline item:

> `bp-engine` is a soft-decision decoder, not a codec and not a graph. It
> receives a Tanner-graph adjacency and a vector of channel log-likelihood
> ratios, runs iterative message passing to a schedule, and returns
> a-posteriori LLRs and hard decisions. Graph topology, neighbour generation,
> and hard-decision erasure peeling belong to `sgraph`; field arithmetic and
> packed-buffer kernels belong to `fgf`; dense and hybrid linear algebra belong
> to `gfm`; wire formats, matrix and degree-distribution design, protograph
> lifting, puncturing, and codec shells belong to consumers. This crate owns the
> message-passing schedules and the LLR/message-buffer SIMD kernels, and nothing
> else.

Rust imports use the package's library identifier, `bp_engine`.

## Hard rules

1. **One object.** The crate owns *soft-decision message passing*. Graph
   topology stays in `sgraph`: reuse its `VarId`/`CheckId`, `Binary`/
   `Weighted<F>`, and `NeighborGen` generators; do not re-implement neighbour
   generation, degree distributions, or a second erasure peeler. The engine's
   own CSR is a *message* layout (an edge is a mutable LLR), not a general graph
   object — that is what earns it a place here rather than in `sgraph`.
2. **Kernel ownership (ground rule 2).** `bp-engine` owns the message-buffer
   layout, so it owns the kernels over it. Every intrinsic lives under
   `src/kernel/`, behind runtime feature detection, with a module-local
   `#![allow(unsafe_code)]`; the crate root is `#![warn(unsafe_code)]` +
   `#![deny(unsafe_op_in_unsafe_fn)]`. Unsafe `#[target_feature]` calls check
   every feature they name. Every SIMD update kernel is differentially tested
   against the scalar reference, tails included.
3. **No field loops.** Non-binary (q-ary) message passing routes GF(2^m)
   arithmetic through `fgf::ops`; the crate hand-rolls no field kernel. LLR
   arithmetic (integer saturating add/min/sign) is the crate's own domain and is
   not field arithmetic.
4. **Backend selection is single-source.** `simdispatch` owns detection,
   ordering, and the downgrade-only `SIMD_BACKEND` override.
   `kernel::BP_ENGINE_TIERS` lists the tiers this crate implements; resolution
   is `Selection::new("SIMD_BACKEND").supports(BP_ENGINE_TIERS).resolve()`
   memoized in a `LazyLock<Backend>`. Do not add a crate-local CPU probe or
   environment override.
5. **Non-convergence is not an error.** Only structural faults (LLR-length
   mismatch, geometry overflow) are `DecodeError`. Running out of iterations
   with unsatisfied checks is a reported outcome, checked with `checked_mul` at
   the public boundary and `debug_assert!` in kernels.
6. **Allocation-free steady state.** Decoders are scratch-owning objects with a
   reusable-workspace form; message buffers are allocated once and reused across
   iterations and codewords. Proven by a counting global allocator in
   `tests/zero_alloc.rs`, not asserted in prose.
7. **Determinism is a wire property.** Message-update order within a schedule,
   quantization scale, and any fixed-point rounding are frozen behaviours: a
   change is a format break guarded by fixtures, not a refactor. No `rand`;
   tests use a fixed-seed generator.
8. **Numbers live in `BENCHMARKS.md`.** Crossover thresholds (flooding↔layered,
   scalar↔SIMD, quantization bit-width) carry the measurement that set them and
   a pointer to the benchmark record. No throughput numbers in doc comments.

## Backend selection

`simdispatch` is the single source for backend detection, ordering, and the
stack-wide downgrade-only `SIMD_BACKEND` override. `kernel::BP_ENGINE_TIERS`
contains the tiers implemented here — the integer-SIMD widths (`V3`/AVX2,
`V2`/SSSE3, `Neon`, `Wasm128`, `Scalar`); the GFNI/crypto tier buys nothing for
LLR arithmetic and is not listed separately. Do not add a crate-local CPU probe
or environment override.

## Testing

A bug fix includes a regression that fails for the observed bug first. Tests
assert exact values against an independent oracle — never the implementation
under test. Run focused regressions first, then the full matrix:

```sh
cargo test --all-features
cargo test --no-default-features
SIMD_BACKEND=scalar cargo test --all-features
cargo fmt --all --check
cargo clippy --all-targets --all-features -- -D warnings
RUSTDOCFLAGS="-D warnings" cargo doc --all-features --no-deps
```

Performance changes require a recorded `criterion` comparison
(`--save-baseline before` / `--baseline before`); do not commit a crossover
threshold on reasoning alone.

## Dependencies

Three runtime dependencies, all pinned by rev: `simdispatch` (backend
selection), `sgraph` (Tanner-graph topology), and `fgf` (GF(2^m) arithmetic
for non-binary message passing). `rayon` is optional and default-off
(`parallel`). `criterion` is the dev-only benchmark harness. Non-binary graph
coefficients enter through `sgraph`'s `Weighted<F>` seam. Swap sibling revs in
the same sitting as the dependents, bottom-up.
