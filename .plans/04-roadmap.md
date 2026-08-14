# Roadmap

Each phase ends on an observable, checkable result. A compile-only scaffold is
not evidence for an algorithm; the oracles named in
[`03-algorithms.md`](03-algorithms.md) are.

**Phase 2 is the correctness gate** and **Phase 5 is the proof phase.** Phases
0–2 build the substrate and a working scalar decoder; Phase 2 is where a
standard code decodes to a published BER waterfall and the BEC limit matches
`sgraph`'s peeler. Phase 5 is where the SIMD kernels make it fast — the reason
the crate exists rather than a hundred lines inlined in each consumer. Nothing
after a gate starts before it passes.

Phases 0–5 are release 0.1. Phases 6–9 are optional scope, gated individually.

---

## Phase 0 — Scaffold and conventions  *(done)*

Manifest, kernel-owner lint posture, `error.rs`, `README.md`, `LICENSE`,
`CHANGELOG.md`, `AGENTS.md` per [`05-conventions.md`](05-conventions.md).
`simdispatch` and `sgraph` enter as dependencies, pinned by rev; `rayon` is a
no-op `parallel` feature.

**Acceptance (met):** `cargo fmt --all --check`; `cargo clippy --all-targets
--all-features -- -D warnings` and `--no-default-features`; `cargo test`,
`--all-features`, `--no-default-features`; `RUSTDOCFLAGS="-D warnings" cargo doc
--all-features --no-deps`. `DecodeError` defined; no algorithm claimed.

---

## Phase 1 — The message graph  *(done)*

`graph/csr.rs`, `graph/build.rs`, `llr/repr.rs`.

`MessageGraph`: the two-CSR bipartite adjacency (I1, I6), built once from any
`sgraph::NeighborGen` (and from `ExplicitMatrix` for structured codes) by
iterating `CheckId(0..m)`, sorting each row, and counting-sort inverting to the
variable CSR. `u32` indices with a `checked` construction boundary (I9). The
`Llr` trait and `i8`/`i16`/`f32` representations with saturation and the
`INFINITY` sentinel.

**Acceptance:**

- Round-trip: for a random `NeighborGen`, the forward CSR reproduces
  `neighbors(c)` for every check (as a set), and the inverse CSR's variable
  adjacency equals the transpose — checked by an independent transpose of the
  edge list;
- edge count, per-check degree, and per-variable degree match a direct count
  over the generator;
- an `ExplicitMatrix` ingested and rebuilt yields the same adjacency as reading
  its `row(i)` directly;
- geometry overflow (`n`, `m`, or `E` exceeding `u32`) returns
  `GeometryOverflow`, and state is unchanged;
- `tests/zero_alloc.rs`: building reuses `NeighborBuf`; the graph allocates only
  its final arrays, and nothing per-check after warm-up.

---

## Phase 2 — Scalar decoder. **Correctness gate.**  *(done)*

`decode/`, `llr/quantize.rs`, `kernel/scalar.rs`.

Flooding schedule, `SingleParity` check node with sum-product and min-sum
(OMS/NMS/self-corrected), the extrinsic variable sum, per-iteration syndrome
early termination, and channel quantization for BI-AWGN/BSC/BEC. `f32` and `i8`.

**Acceptance — this decides whether 0.1 is real:**

- **Tree exactness:** on a cycle-free graph at `k ≤ 12`, SPA's a-posteriori signs
  and marginals equal brute-force MAP over all `2^k` codewords;
- **BER waterfall:** a 5G NR (BG2) or 802.11n QC-LDPC decoded over BI-AWGN across
  an Eb/N0 sweep matches the waterfall region of a published curve within a
  recorded tolerance, flooding + SPA and flooding + OMS both;
- **min-sum vs SPA:** OMS closes most of the min-sum↔SPA gap; the compressed
  check state agrees bit-for-bit with the naive `O(d²)` form;
- **BEC equivalence:** on pure-erasure inputs, the soft decode recovers exactly
  the bit set `sgraph::Peeler` recovers, across randomized erasure patterns;
- **non-convergence is an `Outcome`, not an `Err`** (I2); the only `Err`s are
  `LlrLenMismatch` and `GeometryOverflow`, each with state-preservation checks;
- `tests/zero_alloc.rs`: `decode` allocates nothing after construction (I5);
- fixed seeds throughout; no `rand`.

---

## Phase 3 — Schedules  *(done)*

`decode/schedule.rs`.

Row-layered and shuffled schedules; `LayeredWindow` for spatially-coupled codes.
Layered updates a-posteriori LLRs in place across layers within an iteration.

**Acceptance:**

- every schedule converges to the *same codeword* as flooding on the same graph
  and channel, across the fixture set (I12);
- layered and shuffled reach convergence in no more iterations than flooding on
  average, measured on the standard codes and recorded in `BENCHMARKS.md`;
- `LayeredWindow` decodes a coupled chain with a sliding window and matches a
  full flooding decode of the same chain;
- steady-state zero allocation for every schedule.

---

## Phase 4 — Fixed-point and the error floor  *(done)*

`llr/quantize.rs` (quasi-uniform), `i16`.

Uniform and quasi-uniform quantization; `int16` for headroom; the frozen-scale
policy (I4).

**Acceptance:**

- the `i8` decoder tracks the `f32` decoder's BER within a recorded margin in the
  waterfall region;
- quasi-uniform quantization lowers the error floor versus plain uniform on the
  same code, shown by driving both into the floor region and recording the
  crossover FER;
- the quantization scale, `MAX`, `INFINITY`, and OMS `β` are frozen in fixtures;
  changing any of them is caught as a fixture diff (I4);
- `i8`/`i16`/`f32` agree on hard decisions above the floor.

---

## Phase 5 — SIMD kernels. **Proof phase.**  *(done)*

`kernel/x86.rs`, `kernel/aarch64.rs`, `kernel/wasm.rs`, `kernel/mod.rs` dispatch.

`int8` saturating add/min/abs/sign kernels for the variable sweep and the
compressed check-node update, per backend; the `BP_ENGINE_TIERS` ladder; the
aligned, stride-1 message layout (I6). Byte-identical to the scalar reference.

**Acceptance — this is why the crate exists:**

- **byte-identical:** every SIMD kernel produces the same per-iteration messages
  and the same hard decisions as `kernel::scalar` on every fixture, at every
  forced backend (`SIMD_BACKEND=v3|v2|scalar`, and `neon` on `aarch64`), tails
  and padding included;
- throughput scales with lane width across `scalar → v2 → v3` on the standard
  codes, recorded in `BENCHMARKS.md` with hardware, rustc version, and command
  line (I11), following `fgf`'s measurement hygiene (interleave base/new,
  maximum of ≥3 runs, a 1.00x control);
- the message layout's alignment and stride are properties: base aligned to
  `Backend::lane_bytes()`, per-node runs are contiguous, padding neutral and
  staying neutral (I6);
- `unsafe` lives only under `src/kernel/` and every `#[target_feature]` fn checks
  its features (I8); a test greps for `unsafe` outside `kernel/` and fails on a
  second site;
- builds and tests `--no-default-features` (scalar) and on `wasm32-wasip1`.

---

## Phase 6 — Kernel tuning and crossovers  *(done)*

Flooding↔layered and scalar↔SIMD crossovers per (code shape, backend); the
compressed-check state layout (min/2nd-min/argmin/sign) tuned for the SIMD
sweep; early-termination syndrome-check cadence.

Nothing lands here on reasoning. Every choice is a measured A/B against its twin,
both kept compiled, with the ratio in a comment and the number in
`BENCHMARKS.md` (I11).

**Acceptance:** every dispatch decision has an A/B in `BENCHMARKS.md`; twins
agree byte-for-byte at every forced backend; no regression on any Phase 2–5
benchmark.

---

## Phase 7 — Parallelism  *(done)*

`parallel` feature, `rayon`, default off. **Frame axis only:** independent
codewords decoded across threads (`par_iter` over a batch), the inter-frame
strategy AFF3CT uses. The message passing within a single decode stays serial —
it is an inherently sequential graph iteration, and the layered schedule's
in-place updates forbid intra-decode threading.

**Acceptance:** identical results with the feature on and off, on every fixture;
throughput scaling on 2/4/8/16 threads recorded; the crate still builds and
tests `--no-default-features` and on `wasm32-wasip1`; no `rayon` in the
dependency tree without the feature, asserted by a CI dependency-tree check.

---

## Phase 8 — Non-binary message passing  *(done)*

`nonbinary/`. Length-`q` vector messages over `sgraph::Weighted<F>` (I10), the
Walsh–Hadamard-domain check update (field arithmetic through `fgf::ops`, I3), and
Extended Min-Sum truncation. The Lab-STICC GF(256) fixture supplies the q-ary
consumer and published behavioural oracle.

**Acceptance:** the WHT check update agrees with the naive `O(q²)` field
convolution; EMS with `n_m = q` equals independently computed untruncated
q-ary min-sum and preserves dominant decisions as `n_m` shrinks; the published
GF(256) BER curve matches within its frozen tolerance; the binary engine's
benchmark is unchanged (the domain split, I10, adds no binary-path cost).

---

## Phase 9 — Optional scope, each gated separately

None starts without a consumer that demonstrably needs it.

- **AVX-512 / 64-byte tier.** Gated on the stack enabling the deferred AVX-512
  tier in `simdispatch` (currently deferred in `fgf`).
- **Adaptive `α`/`β`** (per-iteration or per-node offset schedules). Gated on a
  measured BER win over the fixed OMS default.
- **Layered SIMD across the QC lifting size** (intra-frame vectorization for
  structured codes, the srsRAN strategy). Gated on a structured-code consumer
  whose lifting size exceeds a lane width.
