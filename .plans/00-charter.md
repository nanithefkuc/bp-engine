# Charter

`bp-engine` is the Belief Propagation node of the FEC stack: soft-decision,
iterative message-passing decoding over a Tanner graph, underneath every Wave 2
codec that decodes a low-density or lattice code from noisy channel
observations. Everything in this planning set defers to this document.

## What `bp-engine` is

`bp-engine` is a **decoder, not a codec and not a graph.** It owns the resident
message graph (the edge-indexed forward and inverse adjacency that carries a
mutable message per edge), the message-passing schedules (flooding, layered,
shuffled), the variable- and check-node update rules (sum-product and the
min-sum family), the fixed-point LLR representation, and the SIMD kernels over
its message-buffer layout.

It exists because nothing in the repository does soft-decision decoding, and the
one crate that owns Tanner-graph topology — `sgraph` — explicitly disclaims it
(`sgraph/src/lib.rs:10-12`, `sgraph/README.md:20-22`). `sgraph`'s peeler is a
hard-decision erasure engine; `gldpc`, `gldlc`, and `sc-ldpc` all need the soft
engine that runs on the same graph.

## The one-sentence scope

**Given a Tanner-graph adjacency and a vector of channel LLRs, pass messages to
a schedule until the checks are satisfied or a budget is spent, and return
a-posteriori LLRs and hard decisions; never construct the code that produced the
graph.**

## Scope boundary

Copy this into `src/lib.rs` and `AGENTS.md` verbatim:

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

This is the rule that decides every borderline item in
[`01-landscape.md`](01-landscape.md).

### In scope

| Area | Why it is here |
| --- | --- |
| **The resident message graph** — edge-indexed forward (check→variable) and inverse (variable→check) CSR, one mutable message slot per edge | Message passing needs both directions resident at once. `sgraph` exposes neither a public bipartite CSR nor its private reverse adjacency (`sgraph/src/peel/mod.rs:3-6`). This is a message-storage layout, not a topology object. |
| **Variable-node update** — extrinsic LLR sum | `L_{v→c} = L_ch + Σ_{c'≠c} L_{c'→v}`. The cheap half; SIMD-parallel across a variable's edges. |
| **Check-node update** — sum-product and the min-sum family | Sum-product via the `φ(x) = −log tanh(x/2)` transform; min-sum via `(∏ sign)·min|·|` with normalized (NMS), offset (OMS), and self-corrected corrections. The expensive half and the crate's kernel focus. |
| **Schedules** — flooding, row-layered, shuffled | Flooding is the SIMD-friendly baseline and the oracle; layered roughly halves iterations to convergence and is the default for structured graphs. |
| **Fixed-point LLR representation** — `int8`/`int16` with saturation and an infinity sentinel; `f32` reference | Every high-throughput decoder is fixed-point; the quantization scale is a frozen behaviour, and the error floor depends on it. |
| **Early termination** — per-iteration syndrome (parity) check | The single largest throughput win at low noise: stop the instant every check is satisfied. |
| **SIMD kernels over the message layout** | Ground rule 2: `bp-engine` owns the message-buffer layout, so it owns the kernels over it. Runtime-dispatched through `simdispatch`. |
| **The BEC/erasure limit, by delegation** | On the erasure channel BP degenerates to peeling; the soft engine subsumes it but *defers* to `sgraph`'s cheaper dedicated peeler rather than re-implementing it. |
| **Non-binary (q-ary) message passing** — deferred, scaffolded behind `sgraph::Weighted<F>` | GF(2^m) codes need vector messages and a Walsh–Hadamard check update; kept out of 0.1 but its seam is reserved (I10). |

### Out of scope

| Area | Where it belongs |
| --- | --- |
| Tanner-graph topology, neighbour generation, degree distributions, protograph lifting, QC expansion | `sgraph`. We consume `NeighborGen`/`ExplicitMatrix` and reuse `VarId`/`CheckId`/`Binary`/`Weighted<F>`; we do not generate edges. |
| Hard-decision erasure peeling, the peel↔solve fixpoint | `sgraph::Peeler`/`Resolver`. The soft engine is a different algorithm, not a parameterization of peeling. |
| Field arithmetic, GF(2^m) kernels, `#[target_feature]` field loops | `fgf`. Non-binary message passing routes field arithmetic through `fgf::ops`; LLR arithmetic (integer saturating add/min/sign) is *not* field arithmetic and is ours. |
| Dense/hybrid linear algebra, residual solve, inactivation | `gfm`. A BP decoder that stalls hands off to a linear solve *in the consumer*, not here. |
| Lattice arithmetic, real/complex quantization | `lattica`. `gldlc` composes `lattica` and `bp-engine`; neither absorbs the other. |
| Matrix *design*, degree-distribution optimization, density evolution, EXIT charts | Consumers and offline tooling. We decode a given graph; we do not design or analyze it. |
| Wire formats, puncturing, rate adaptation, HARQ, codec shells | Consumers. |
| List decoding, algebraic decoding, Guruswami–Sudan | `gs-engine`, our peer L2 engine. No edge in either direction. |

### Deliberately deferred, not rejected

- **Frame-axis parallelism.** `rayon`, feature-gated, default off, batched
  independent codewords across threads. Phase 7.
- **`archmage`/`simdispatch` token adoption beyond `Selection`.** We resolve a
  `Backend` and dispatch, exactly as `butterfly-fft` does; no direct token
  plumbing unless a kernel needs it.
- **Density evolution / decoding-threshold tooling.** Analysis, not decoding.
  Lives in offline tooling or a consumer, never on the hot path.

## Load-bearing invariants

Numbered because the roadmap's acceptance criteria cite them. Violating one is a
bug even when the tests pass.

**I1 — One object: message passing, not topology.** The crate reuses `sgraph`'s
`VarId`/`CheckId`, `Binary`/`Weighted<F>`, and `NeighborGen` generators and adds
no second neighbour generator, degree distribution, or erasure peeler. The
message CSR stores *messages*, keyed by an edge; it is not a general graph
object and does not duplicate `sgraph`.

**I2 — Non-convergence is normal, not an error.** A decode that exhausts its
iteration budget with unsatisfied checks returns a report (final LLRs, hard
decisions, satisfied-check count, iterations spent), never a panic and never an
`Err`. Only *structural* faults — an LLR vector whose length mismatches the
variable count, a geometry product that overflows — are `DecodeError`.

**I3 — LLR arithmetic is ours; field arithmetic is `fgf`'s.** Integer saturating
add/min/abs/sign over LLRs is the crate's own kernel domain. GF(2^m) arithmetic,
when non-binary message passing lands, goes through `fgf::ops` with no
hand-rolled field loop (ground rule 3, and `gfm` I9's precedent).

**I4 — Determinism is a wire property.** Message-update order within a schedule,
the quantization scale, saturation limits, and any fixed-point rounding are
frozen behaviours. A change to any of them is a format break — it changes which
bits a peer decodes — guarded by frozen fixtures, not a refactor.

**I5 — Steady-state zero allocation.** Every decoder is a scratch-owning object:
message buffers, the compressed check state, and the syndrome are allocated once
at construction and reused across every iteration and every codeword. Proven by
a counting global allocator in `tests/zero_alloc.rs`, not asserted in prose.

**I6 — The message layout is a type invariant.** Messages for a node's edges are
contiguous and aligned so the node sweep is stride-1, branch-free, and runs a
whole SIMD register with no tail branch; the base is aligned to
`Backend::lane_bytes()` and padding is a neutral value (0 for LLRs) that stays
neutral. This is where the SIMD win comes from and it is unreachable if the
layout is merely usually contiguous.

**I7 — Backend selection is single-source.** `kernel::BP_ENGINE_TIERS` lists the
tiers this crate implements; resolution is
`Selection::new("SIMD_BACKEND").supports(BP_ENGINE_TIERS).resolve()`, memoized in
a `LazyLock<Backend>`, exactly as `fgf`'s `FGF_TIERS` and `butterfly-fft`'s
`BUTTERFLY_FFT_TIERS` do (`fgf/src/kernel/mod.rs:157-173`,
`butterfly-fft/src/core/kernel/mod.rs`). No crate-local CPU probe, no per-crate
env override.

**I8 — `unsafe` only in kernel modules.** The crate root is
`#![warn(unsafe_code)]` + `#![deny(unsafe_op_in_unsafe_fn)]`; every intrinsic
lives under `src/kernel/` behind a module-local `#![allow(unsafe_code)]`, and
every `#[target_feature]` function checks each feature it names. Everything
outside `src/kernel/` is safe Rust.

**I9 — The public boundary validates; kernels assert.** Geometry is checked with
`checked_mul` at the public entry point and returns a typed error naming the
offending value and the limit. Internal kernels use `debug_assert!` and may not
be reached with invalid geometry. A caller must never reach a panicking slice
index inside a kernel.

**I10 — Two message domains, one API shape, no unification.** Binary BP carries a
scalar LLR per edge; non-binary BP carries a length-`q` vector per edge with a
different check update (WHT). They share the schedule engine, the graph, the
error types, and the API shape; they share no inner loop, and no generic
parameter pretends otherwise. This is `gfm`'s I8 applied to messages.

**I11 — Measured crossovers are load-bearing comments.** Every dispatch choice
that depends on a threshold — flooding↔layered, scalar↔SIMD, `int8`↔`int16`,
the OMS offset and NMS scale — carries the measurement that set it and a pointer
to `BENCHMARKS.md`. Numbers live in `BENCHMARKS.md` and nowhere else.

**I12 — Independent oracle, always.** Min-sum is checked against sum-product;
SIMD is checked against the scalar reference bit-for-bit (within quantization);
the BEC limit is checked against `sgraph`'s peeler; and BER waterfalls are
checked against published curves for a standard code. An implementation is never
its own oracle.

## Settled decisions

1. **`bp-engine` depends on `sgraph`; it does not duplicate it.** `sgraph`
   exposes no reusable adjacency (`sgraph/src/lib.rs:88-102` re-exports no CSR;
   the reverse adjacency is private to `Peeler`, `sgraph/src/peel/mod.rs:3-6`).
   We reuse its identifiers, weights, and `NeighborGen`/`ExplicitMatrix`
   generators, and build our own edge-indexed message CSR by iterating
   `NeighborGen::neighbors(check, &mut NeighborBuf)` over every check and
   inverting. This is the cheapest option, requires no `sgraph` change, and is
   supported by its API today. Whether `sgraph` should eventually expose a
   shared CSR is [`08-risks.md`](08-risks.md) D1.
2. **Min-sum is the default; sum-product is the oracle and an exact opt-in.**
   Offset min-sum (OMS) in fixed point is the fast path every field decoder
   uses; sum-product is numerically better but spends a transcendental per edge.
   We ship both, default to OMS, and use SPA as the accuracy oracle (I12).
3. **Fixed-point `int8` LLRs are the default representation.** Matching srsRAN
   and AFF3CT practice: `int8` with saturation to `±LLR_MAX` and a reserved
   `±LLR_INFINITY` sentinel. `int16` and `f32` are available; the scale is a
   frozen parameter (I4). Quasi-uniform quantization (Zhang–Siegel) is the
   error-floor mitigation, opt-in.
4. **Layered is the default schedule for structured graphs; flooding is the
   baseline and the oracle.** Row-layered decoding roughly halves iterations
   (Hocevar). Flooding is trivially data-parallel and is the differential oracle
   for every other schedule.
5. **Non-binary BP is deferred to Phase 8, behind a reserved seam.** The binary
   engine ships first; the `Weighted<F>` seam and the domain split (I10) are
   designed in from the start so q-ary is an addition, not a rewrite.
6. **The BEC is `sgraph`'s, not ours.** The soft engine handles erased bits as
   `L = 0` correctly, but a pure-erasure workload should use `sgraph`'s peeler.
   We test the equivalence (I12); we do not compete on it.

## Dependencies

Stated in full in [`05-conventions.md`](05-conventions.md) § Dependencies. In one
line: **`simdispatch` and `sgraph` pinned by rev, `rayon` optional and off,
`criterion` for benches, nothing else** — `fgf` enters only with non-binary
message passing, and then through `sgraph`'s `Weighted<F>`.
