> [!WARNING]
> This library was made with the help of AI. While the library has tests
to check for regressions, things may break. Audit the code yourself, or with
your own agent before using.

# bp-engine - Soft-decision message passing

`bp-engine` provides a shared soft-decision, iterative message-passing decoder
for Tanner-graph codes: channel log-likelihood ratios in, a-posteriori LLRs
and hard decisions out. `gldpc`, `gldlc`, and `sc-ldpc` differ in how their
graphs are generated and their messages corrected, not in the message-passing
loop that consumes them — that loop is this crate.

## Usage

The MSRV is Rust 1.89.

`bp-engine` is distributed through git only; it is not published to
[crates.io](https://crates.io). It depends on `fgf`, `sgraph`, and
`simdispatch` by git, so depend on it the same way, and pin the same revisions
across every crate you use so cargo resolves one copy — neighbour generation
feeds downstream wire formats, so a floating dependency is a format-break risk.

```toml
[dependencies]
bp-engine = { git = "https://github.com/nanithefkuc/bp-engine" }
```

### Features

| Feature | Result |
| --- | --- |
| default (`std`, `simd`) | runtime CPU detection, process-wide backend caches, SIMD LLR kernels |
| `std` without `simd` | portable scalar kernels |
| `parallel` | frame-axis (batched-codeword) parallelism via `rayon`; off by default |
| `--no-default-features` | `no_std` + `alloc`, portable scalar kernels |
| `internals` | unstable implementation APIs, exempt from compatibility guarantees |

### Binary decoding

Build a `MessageGraph` from an adjacency, pick a check update and a schedule,
then decode channel LLRs:

```rust
use bp_engine::{Decoder, MessageGraph, Schedule, SingleParity};
use sgraph::ExplicitMatrix;

let parity = ExplicitMatrix::new(
    vec![0, 3, 6],
    vec![0, 1, 2, 2, 3, 4],
    5,
)
.unwrap();
let graph = MessageGraph::from_explicit(&parity).unwrap();
let mut decoder = Decoder::new(
    graph.clone(),
    SingleParity::offset_min_sum(0.25),
    Schedule::Layered,
    20,
)
.unwrap();
let outcome = decoder.decode(&[1.4, -0.2, 0.8, 1.7, 0.9]).unwrap();
println!("converged: {}, hard bits: {:?}", outcome.converged, outcome.hard);
```

Decoder state is reusable and allocation-free after construction. Syndrome
early termination checks every second iteration by default, with a per-decoder
cadence override via `set_syndrome_cadence`; the final iteration is always
checked. Independent decoder states decode a frame batch through
`decode_batch`, which preserves frame order and validates the whole batch
before changing any decoder — a serial iterator without `parallel`, Rayon's
indexed parallel iterator with it.

| Schedule | Behaviour |
| --- | --- |
| `Flooding` | update all checks from the previous variable sweep, then all variables; the measured general-CSR default |
| `Layered` | process check rows in order, updating posterior LLRs in place |
| `Shuffled` | process variables in order, immediately refreshing incident checks |
| `LayeredWindow { span }` | process consecutive check rows in layered windows of `span` rows |

| Check node | Behaviour |
| --- | --- |
| `SumProduct` | exact LLR-domain sum-product |
| `MinSum` | uncorrected min-sum |
| `NormalizedMinSum { alpha }` | min-sum with outgoing magnitudes multiplied by `alpha` |
| `OffsetMinSum { beta }` | min-sum with `beta` subtracted from outgoing magnitudes |
| `SelfCorrectedMinSum { beta }` | offset min-sum plus variable-message sign-flip suppression |

| Representation | Channel scale | Default OMS `beta` |
| --- | ---: | ---: |
| `f32` | real values | 0.25 |
| `i8` | 4 | 1 |
| `i16` | 256 | 64 |

Channel maps `awgn_llr`, `bsc_llr`, and `bec_llr` build real LLRs;
`UniformQuantizer` and `QuasiUniformQuantizer` map them onto the chosen
representation, the quasi-uniform spacing widening the high-magnitude bins to
fight the quantization error floor. The scales and offsets above are frozen
policy — see [BENCHMARKS.md](BENCHMARKS.md).

### q-ary decoding

For GF(2^m) codes, build the graph from a weighted neighbour generator and
message with length-`q` log-reliability vectors:

```rust
use bp_engine::{QaryMessage, sum_product_check};
use fgf::{Gf8, gf8};

let incoming = [
    QaryMessage::<Gf8>::certain(gf8::Elem::from_raw(7)).unwrap(),
    QaryMessage::<Gf8>::uniform().unwrap(),
];
let outgoing =
    sum_product_check(&incoming, &[gf8::Elem::ONE, gf8::Elem::ONE]).unwrap();
assert_eq!(outgoing.len(), 2);
```

`WeightedMessageGraph::from_generator` materializes any
`sgraph::NeighborGen<Weight = Weighted<F>>`; `NonBinaryDecoder` then consumes
one `QaryMessage<F>` per variable with the flooding, layered, shuffled, and
windowed schedules of the binary decoder, and its resident state is
allocation-free while decoding. Field arithmetic routes through `fgf::ops`; the
crate hand-rolls no field kernel.

| Algorithm | Behaviour |
| --- | --- |
| `NonBinaryAlgorithm::SumProduct` | exact; check updates run in the WHT domain |
| `NonBinaryAlgorithm::ExtendedMinSum { retained }` | keeps the strongest `retained` symbols per max-plus convolution; `retained == q` is untruncated q-ary min-sum, not sum-product |

## Building

`bp-engine` builds on stable Rust (edition 2024, MSRV 1.89) with no extra
tooling or target-feature flags — SIMD kernels are selected at runtime:

```sh
cargo build                        # default: std + simd
cargo build --no-default-features  # portable no_std + alloc
cargo test --all-features
```

## Design

`bp-engine` is a soft-decision decoder, not a codec and not a graph: it never
constructs the code whose graph it decodes. Topology, neighbour generation, and
erasure peeling belong to `sgraph` — its `VarId`/`CheckId` and
`Binary`/`Weighted<F>` edges are reused as-is — while the resident message
graph, the edge-indexed forward (check→variable) and inverse (variable→check)
adjacency carrying one mutable LLR per edge, is this crate's buffer layout.
Because the layout lives here, the SIMD kernels over it live here too,
selected at runtime through `simdispatch`. Wire formats, matrix and
degree-distribution design, protograph lifting, puncturing, rate adaptation,
and codec shells stay with the consumer.

The engine is soft-decision throughout. Where `sgraph`'s peeler answers
"known / unknown / retired" over an erasure channel, `bp-engine` answers
"how likely is each bit a one" over a soft channel (BI-AWGN, BSC), and
reduces to peeling only in the erasure limit.

## Kernels

Runtime-dispatched integer kernels cover the binary LLR message updates:

| Target | Result |
| --- | --- |
| x86/x86_64 | SSE2 / SSE4.1 / AVX2 runtime dispatch |
| AArch64 | NEON runtime dispatch |
| wasm32 + `simd128` | WebAssembly vector kernels |
| other targets | portable scalar kernels |

Selection follows `simdispatch`'s downgrade-only `SIMD_BACKEND` override, and
per-check scalar/SIMD cutoffs follow measured crossovers — both recorded in
[BENCHMARKS.md](BENCHMARKS.md), not asserted here.

## Benchmarks

`cargo bench --all-features --bench decode` measures single-frame decoding;
`cargo bench --all-features --bench batch` measures frame-axis parallelism.
Measurement and reproduction notes are in [BENCHMARKS.md](BENCHMARKS.md).

## License

MIT - see [LICENSE](LICENSE)