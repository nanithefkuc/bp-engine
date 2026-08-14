# Conventions

Distilled from `butterfly-fft/AGENTS.md`, `sgraph/.plans/05-conventions.md`, and
`gfm/.plans/05-conventions.md`. Where the siblings disagree, the choice and its
reason are stated. `bp-engine` follows the **kernel-owner** siblings (`fgf`,
`butterfly-fft`), not the composition-only ones (`sgraph`, `gfm`), because it
carries its own intrinsics.

## Dependencies

**Two runtime dependencies. This is a hard constraint, not a preference.**

| Dependency | Kind | Version / pin | Why | Feature-gated |
| --- | --- | --- | --- | --- |
| `simdispatch` | **runtime, required** | git, **pinned by rev** (`5940194`, the `v0.0.0` tag every kernel owner pins) | Backend detection, ordering, and the `SIMD_BACKEND` override (I7). `default-features = false`; `std` forwarded through this crate's `std`. | no |
| `sgraph` | **runtime, required** | git, **pinned by rev** (`b9a9d28`) | Tanner-graph topology: `VarId`/`CheckId`, `Binary`/`Weighted<F>`, `NeighborGen` and generators (I1). `default-features = false`; `std`/`simd` forwarded. | no |
| `rayon` | runtime, optional | `1` | Frame-axis parallelism, Phase 7. | `parallel`, **default off** |
| `criterion` | dev | `0.8`, `default-features = false`, `features = ["cargo_bench_support"]` | Benchmarks. Matches `sgraph`/`gfm`. | — |

**Nothing else. Ever.** Specifically ruled out:

- **`fgf` as a direct dependency** — until non-binary message passing (Phase 8),
  and then it arrives through `sgraph`'s `Weighted<F>` seam, not a fresh edge.
  Binary BP does no field arithmetic; its LLR kernels are integer SIMD and are
  the crate's own domain (I3).
- **`gfm`, `lattica`, `gs-engine`, `butterfly-fft`** — no edge in the root
  graph. A BP decoder that stalls hands a residual system to a linear solver *in
  the consumer*; `bp-engine` does not depend on `gfm` to do it.
- **`archmage` directly** — capability selection comes through
  `simdispatch::Selection`, exactly as `fgf` and `butterfly-fft` do; no direct
  token plumbing unless a kernel provably needs it (Phase 9).
- **`thiserror`, `anyhow`** — hand-rolled errors, following `sgraph`/`fgf`.
- **A random-number crate** — tests use a fixed-seed generator (the `fgf`
  `noise(len, seed)` convention). No nondeterministic randomness anywhere; the
  channel simulator in tests is seeded and reproducible (I4).

### Why the siblings are pinned by rev

`sgraph`'s neighbour generation is a **wire property**: a check symbol travels
without its graph and the far side regenerates the edge set from the check id
(`sgraph/README.md` § Determinism). A floating dependency turns a generator
tweak into a silent interop break. `simdispatch`'s `Backend` *declaration order
encodes capability*; a floating rev turns a variant reorder into a silent
dispatch change. Pin both, and swap them with the dependents in the same
sitting, bottom-up (root `AGENTS.md` § Push ordering).

## Cargo.toml

The manifest is written and passes Phase 0. Load-bearing choices:

- **`publish = false`, `version = "0.0.0"`.** Nothing publishes until `simdispatch`
  and `fgf` reach 1.0.0 and the `fgf` rename lands.
- **`edition = 2024`, `rust-version = "1.89"`.** Matches the stack.
- **`default = ["std", "simd"]`; `simd` implies `std`.** `simdispatch`'s backend
  cache is a `LazyLock`; a `simd`-without-`std` build would compile and silently
  run scalar. `std = ["simdispatch/std", "sgraph/std"]`,
  `simd = ["std", "sgraph/simd"]`.
- **`parallel` implies `std`, not in `default`.** The crate stays usable on
  `wasm32-wasip1`.
- **Both sibling deps `default-features = false`**, features forwarded — so
  `--no-default-features` is a true `no_std` + `alloc` build all the way down.

## `src/lib.rs` header

Kernel-owner posture (matching `butterfly-fft/src/lib.rs:31-34`), already in
place:

```rust
#![cfg_attr(not(feature = "std"), no_std)]
#![warn(unsafe_code)]
#![deny(unsafe_op_in_unsafe_fn)]
#![warn(missing_docs, missing_debug_implementations)]
#![warn(clippy::pedantic)]
#![allow(clippy::wildcard_imports, clippy::inline_always, clippy::module_name_repetitions)]

extern crate alloc;
```

`warn(unsafe_code)`, not `forbid` — this crate carries intrinsics, so `unsafe` is
allowed under `src/kernel/` behind a module-local `#![allow(unsafe_code)]` and
warned everywhere else (I8). This is the `fgf`/`butterfly-fft` split, not the
`sgraph`/`gfm` `forbid`.

## Naming

- Node identifiers, weights, and generators keep their `sgraph` names — never
  re-hosted or renamed (I1).
- `Backend` and `Selection` keep their `simdispatch` names, re-exported from
  `kernel` like `fgf::kernel` re-exports them.
- Conversions are `from_raw`/`to_raw`; algebraic constants uppercase; hot
  wrappers `#[inline]`; a maybe-absent query returns `Option`.
- Anything returning a collection on a per-decode path also has a reusable-buffer
  form; the scratch object is the `Decoder` itself (I5).
- `_into` suffix for the append-into-caller-buffer forms, following `srs`.

## Module and doc style

`lib.rs` and every `mod.rs` hold declarations only; all public items re-exported
at the crate root. Test placement follows visibility: in-module `#[cfg(test)]`
for private state, `tests/` for the public surface.

Hard bans in rustdoc: development history, phase numbers, downstream-private
crate names, and **throughput numbers**. `BENCHMARKS.md` is the only place that
holds a number, a CPU name, a rustc version, or a command line (the `fgf` policy,
I11).

## Errors

Hand-rolled, one `src/error.rs`, `#[non_exhaustive]` enum, struct variants
carrying the offending value and the limit, manual `Display` with inline-captured
args, `std::error::Error` under `std`, a `# Errors` section on every fallible
public function. Only structural faults are errors (I2).

## Tests

Five layers.

1. **`tests/oracles.rs`** — the reference implementations, written once and never
   optimized: brute-force MAP over `2^k` codewords, the naive `O(d²)` check
   update, the naive `O(q²)` q-ary convolution, a seeded BI-AWGN/BSC/BEC channel.
2. **`tests/decode.rs`, `tests/schedule.rs`, `tests/quantize.rs`** — the public
   surface against those oracles at the shapes and codes the roadmap enumerates,
   including the BER-waterfall gate.
3. **`tests/bec_equiv.rs`** — the differential against `sgraph::Peeler` on
   pure-erasure inputs (§ [`03-algorithms.md`](03-algorithms.md) §5).
4. **`tests/kernels.rs`** — every SIMD kernel byte-identical to `kernel::scalar`
   at every forced backend, tails and padding included; **skips loudly** on a
   backend the host cannot run, following `fgf`'s hardware-gated convention.
5. **`tests/zero_alloc.rs`** — a counting global allocator proving I5 for the
   build path and every decode.

Discipline: never the implementation under test as its own oracle; a bug fix
ships a failing regression first; exact values, not predicates; fixed-seed
channels only; boundary shapes straddle every lane and unroll boundary (SIMD
bugs live in the tail); rank-0 and single-node graphs are cases, not edge cases;
panic tests use `#[should_panic(expected = "…")]`; every error path is tested for
state preservation.

## Benches

`benches/decode.rs`, criterion, `harness = false`. Groups: `build`, `variable`,
`check`, `schedule`, `kernels`, `waterfall-throughput`. Every case warms its
`Decoder` first — the numbers describe the allocation-free steady state
`tests/zero_alloc.rs` proves.

Policy: interleave `base, new, base, new, …`; take the **maximum** of ≥3 runs
per key; keep an unchanged 1.00x control; **do not land a performance change on
reasoning alone.** Benchmarks are not CI correctness checks.

## CI

`env: RUSTFLAGS: -D warnings`. Jobs, and the phase that adds each:

- **`check`** (Phase 0, ubuntu): `fmt --check`; `clippy --all-targets` and
  `--all-features`; `cargo test`, `--all-features`, `--no-default-features`;
  `cargo doc --all-features --no-deps` with `RUSTDOCFLAGS: -D warnings`.
  `Swatinem/rust-cache@v2`.
- **`cross`** (Phase 0): build-only for `aarch64-unknown-linux-gnu` and
  `wasm32-unknown-unknown`, `--no-default-features`.
- **`msrv`** (Phase 0): `dtolnay/rust-toolchain@1.89.0`, `cargo build --all-features`.
- **`backends`** (Phase 5): the full suite under `SIMD_BACKEND=v3`, `v2`,
  `scalar`, each asserting the backend it actually selected and failing loudly if
  the host could not provide it.
- **`aarch64`** (Phase 5, `ubuntu-24.04-arm`): **executes** all feature configs
  natively; cross-execution, not cross-build.
- **`wasm`** (Phase 5): pinned `wasmtime`, `wasm32-wasip1`, `--all-features`,
  `--no-default-features`, and `-C target-feature=+simd128`.
- **`deps`** (Phase 0/8): a dependency-tree assertion — `cargo tree --depth 1`
  contains exactly `fgf`, `simdispatch`, and `sgraph` at default features, adds
  only `rayon` under `parallel`, and contains no `rayon` without that feature.

## AGENTS.md

The crate ships `AGENTS.md` (already written); it carries the scope-boundary
blockquote verbatim from [`00-charter.md`](00-charter.md), the eight hard rules,
the backend-selection note, and the test matrix. It carries no implementation
detail beyond those rules — that belongs in PRs and `CHANGELOG.md`.
