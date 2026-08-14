# Architecture

## Module layout

```
src/
  lib.rs            // declarations, re-exports, lint header, scope boundary. No bodies.
  error.rs          // DecodeError — a small enum for structural faults only (I2)

  graph/
    mod.rs
    csr.rs          // MessageGraph — the resident bipartite CSR (I1, I6). BUILD, not sgraph.
    build.rs        // materialize MessageGraph from a sgraph NeighborGen / ExplicitMatrix

  llr/
    mod.rs
    repr.rs         // Llr trait + I8/I16/F32 representations, saturation, ±infinity sentinel
    quantize.rs     // channel LLR quantization (AWGN/BSC/BEC), uniform + quasi-uniform (I4)

  decode/
    mod.rs
    batch.rs        // ordered frame-axis batch decode; Rayon under `parallel`
    decoder.rs      // Decoder<L, C> — scratch-owning; run(&mut self, &[L]) -> Outcome
    outcome.rs      // Outcome { aposteriori, hard, satisfied_checks, iterations, converged }
    schedule.rs     // Schedule: Flooding | Layered | Shuffled (I12: Flooding is the oracle)
    variable.rs     // variable-node update: extrinsic LLR sum
    check.rs         // CheckNode trait + SinglaParity (min-sum family) + Sum-product
    syndrome.rs     // early-termination parity check

  kernel/
    mod.rs           // BP_ENGINE_TIERS, LazyLock<Backend>, dispatch match. #![allow(unsafe_code)]
    scalar.rs        // portable reference. The differential oracle for every SIMD kernel (I12).
    x86.rs           // #[target_feature] avx2 / ssse3 int8 min-sum kernels
    aarch64.rs       // #[target_feature] neon int8 min-sum kernels
    wasm.rs          // simd128 kernels

  nonbinary/          // q-ary message domain behind the Weighted<F> seam (I10)
    mod.rs
    graph.rs          // MessageGraph topology + check-ordered field coefficients
    vector.rs         // normalized length-q log-reliability message
    decoder.rs        // separate q-ary inner loops over the shared Schedule enum
    outcome.rs        // borrowed q-ary posteriors and field-symbol decisions
    wht.rs            // Walsh-Hadamard sum-product update (Barnault-Declercq)
    ems.rs            // Extended Min-Sum truncation (Declercq-Fossorier)
```

`lib.rs` and every `mod.rs` hold declarations only. All public items are
re-exported at the crate root.

## The resident message graph

The central data structure, and the one thing `sgraph` does not provide
([`01-landscape.md`](01-landscape.md) item 7). A Tanner graph with `n` variable
nodes, `m` check nodes, and `E` edges is stored as **two CSRs over the same edge
set**, plus one message array indexed by edge:

```rust
pub struct MessageGraph {
    // check -> edges: check c owns edges [check_ptr[c], check_ptr[c+1])
    check_ptr: Box<[u32]>,          // len m + 1
    check_var: Box<[u32]>,          // len E: the variable each check-edge touches
    // variable -> edges: variable v owns edges [var_ptr[v], var_ptr[v+1])
    var_ptr: Box<[u32]>,            // len n + 1
    var_edge: Box<[u32]>,           // len E: the edge index, into the check-ordered array
    n: u32,
    m: u32,
    max_check_degree: u32,
    max_var_degree: u32,
}
```

`check_var` is the forward (check→variable) adjacency in check order; `var_edge`
is the inverse permutation grouping the same edges by variable. A message lives
once, at its edge index in check order; the variable sweep reaches it through
`var_edge`. This is the standard two-CSR representation every high-throughput
decoder uses, and it is what makes both the check sweep and the variable sweep
stride-1 in their own order.

**Built once from `sgraph`, never regenerated.** `graph::build` iterates
`CheckId(0..m)`, calls `NeighborGen::neighbors(c, &mut buf)`
(`sgraph/src/neighbors/mod.rs:40-58`), reads `buf.support()`, sorts each row
(edges are deterministic but unsorted upstream), appends to `check_var`, and
counts per-variable degrees; a second pass fills `var_ptr`/`var_edge` by
counting sort. Non-binary graphs additionally store the `Weighted<F>`
coefficient per edge. All lengths are `checked_mul` at this boundary (I9).

**Why `u32` indices.** FEC block lengths reach ~10^5 variables and ~10^6 edges
(5G NR BG1, K = 8448, lifting 384); `u32` covers `2^32` edges, halves the
footprint of the adjacency versus `usize`, and keeps two edge indices in a cache
line. A `checked` cast at construction turns an oversized graph into a
`DecodeError::GeometryOverflow`, not a silent truncation.

## Message domains (I10)

| | Binary (`llr`) | Non-binary (`nonbinary`, Phase 8) |
| --- | --- | --- |
| Message per edge | one LLR (`i8`/`i16`/`f32`) | length-`q` reliability vector |
| Edge weight | `sgraph::Binary` (GF(2)) | `sgraph::Weighted<F>` (GF(2^m)) |
| Variable update | extrinsic sum of LLRs | componentwise sum of log-reliability vectors |
| Check update | `(∏ sign)·min\|·\|` (min-sum) or `φ`-domain sum (SPA) | Walsh–Hadamard-domain product, or EMS truncation |
| Kernel | integer saturating SIMD (ours) | `fgf::ops` for the field part (I3) |

They share `MessageGraph`, the schedule engine, `Outcome`, and `DecodeError`.
They share no inner loop. No generic parameter spans them; a caller picks a
domain by constructing `Decoder` over an `Llr` type or over the vector-message
type.

## LLR representation

```rust
pub trait Llr: Copy + Default {
    const MAX: Self;          // saturation limit
    const INFINITY: Self;     // reserved sentinel for a known bit (BEC / genie)
    fn saturating_add(self, rhs: Self) -> Self;
    fn saturating_sub(self, rhs: Self) -> Self;
    fn abs(self) -> Self;
    fn is_negative(self) -> bool;   // hard decision: 1 iff LLR < 0
}
```

`i8` is the default (Settled decision #3): `MAX = 127` reserving `INFINITY` as a
distinct clamp, matching srsRAN's `LLR_MAX`/`LLR_INFINITY` convention. `i16`
trades throughput for headroom; `f32` is the reference and the SPA domain. The
quantization scale that maps a channel LLR to an `i8` is a frozen parameter
(I4), documented in `BENCHMARKS.md` with the BER curve that set it.

**Saturation is not optional.** An unclamped min-sum grows message magnitudes
without bound and both overflows fixed point and raises the error floor
(Zhang–Siegel). Every add saturates to `±MAX`; `INFINITY` is sticky.

## The decoder

```rust
pub struct Decoder<L: Llr, C: CheckNode<L>> {
    graph: MessageGraph,        // borrowed or owned; built once
    check_msg: Box<[L]>,        // one per edge, check-ordered (I6)
    var_msg: Box<[L]>,          // scratch for the variable sweep
    aposteriori: Box<[L]>,      // per variable
    check: C,                   // the check-node rule (min-sum / SPA / component code)
    schedule: Schedule,
    max_iters: u32,
}

pub struct Outcome<'a, L> {
    pub aposteriori: &'a [L],   // final per-variable LLRs
    pub hard: &'a [u8],         // packed hard decisions
    pub iterations: u32,
    pub satisfied_checks: u32,
    pub converged: bool,        // all checks satisfied
}

impl<L: Llr, C: CheckNode<L>> Decoder<L, C> {
    pub fn new(graph: MessageGraph, check: C, schedule: Schedule, max_iters: u32) -> Self;
    pub fn decode(&mut self, channel: &[L]) -> Result<Outcome<'_, L>, DecodeError>;
    pub fn reset(&mut self);
}
```

`decode` validates `channel.len() == graph.n` (I9), initializes messages from the
channel LLRs, then runs the schedule to `max_iters`, checking the syndrome after
each iteration and stopping the instant every check is satisfied (early
termination). It allocates nothing (I5). Non-convergence returns
`Ok(Outcome { converged: false, .. })`, never `Err` (I2).

## Schedules

```rust
pub enum Schedule {
    Flooding,                 // all checks then all variables, parallel. The oracle.
    Layered,                  // row groups; posteriors updated in place, consumed next layer
    Shuffled,                 // variable groups; column layering
    LayeredWindow { span: u32 },  // sc-ldpc's sliding window over coupled layers
}
```

Flooding is the differential oracle (I12): every other schedule must, on the
same graph and channel, converge to the same codeword (not necessarily the same
per-iteration trajectory). Layered is the default for structured graphs and
roughly halves iterations (Hocevar); it trades data-parallelism for convergence
speed, so its SIMD parallelism is *within* a layer (across the QC lifting size),
not across layers. `LayeredWindow` is the seam `sc-ldpc` drives.

## Check-node abstraction (the one trait a consumer supplies)

```rust
pub trait CheckNode<L: Llr> {
    /// Given the incoming variable→check messages for one check (in edge order),
    /// write the outgoing check→variable messages in place.
    fn update(&self, inbox: &mut [L]);
    /// True iff this check is satisfied by the current hard decisions.
    fn satisfied(&self, hard_bits: &mut dyn Iterator<Item = bool>) -> bool;
}
```

`SingleParity` implements the min-sum family (OMS/NMS/self-corrected) and
sum-product for an ordinary parity check — the common case, and where the SIMD
kernels attach. `gldpc` supplies its own `CheckNode` wrapping a component-code
decoder without touching the schedule engine ([`01-landscape.md`](01-landscape.md)
§4). This is the *only* trait seam that reaches into the update rules; everything
else is a concrete type. There is no `trait Message`, no `trait Graph`.

## Backend handling

`kernel/mod.rs` copies the `fgf`/`butterfly-fft` template exactly
(`fgf/src/kernel/mod.rs:106,157-173`):

```rust
pub use simdispatch::Backend;

// The integer-SIMD widths this crate implements. The GFNI/crypto tier buys
// nothing for LLR arithmetic (no field multiply), so V3GfniCrypto is not listed
// separately and resolution falls through to V3 (AVX2) on such hosts.
pub const BP_ENGINE_TIERS: &[Backend] = &[
    Backend::V3, Backend::V2, Backend::V1,
    Backend::Neon, Backend::Wasm128, Backend::Scalar,
];

#[cfg(feature = "std")]
static BACKEND: LazyLock<Backend> =
    LazyLock::new(|| Selection::new("SIMD_BACKEND").supports(BP_ENGINE_TIERS).resolve());

pub fn backend() -> Backend { /* *BACKEND, or Scalar without std */ }
```

Dispatch is one `match backend()` per node sweep, monomorphizing onto a backend
tag, selecting a `#[target_feature]` kernel confined to `x86.rs`/`aarch64.rs`/
`wasm.rs` (I8). The message layout's alignment comes from `Backend::lane_bytes()`
(`simdispatch/src/backend.rs`): 32 for `V3`, 16 for `V2`/`Neon`/`Wasm128`, 8 for
`Scalar` (I6). No crate-local probe, no `BP_BACKEND` env var (I7).

## Error model

One `src/error.rs`, hand-rolled (no `thiserror`), following `sgraph`/`fgf`.
Only structural faults are errors (I2): graph-construction faults, per-frame
`LlrLenMismatch`, batch-count `BatchLenMismatch`, and `GeometryOverflow`,
`#[non_exhaustive]`, with struct variants carrying the offending value and the
limit, manual `Display`, `std::error::Error` under `std`, and a `# Errors`
section on every fallible public function. Non-convergence is an `Outcome`
field, not an error.
