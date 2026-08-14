> [!WARNING]
> This library was made with the help of AI. While the library has tests
to check for regressions, things may break. Audit the code yourself, or with
your own agent before using.

# bp-engine

**Belief propagation** — a shared soft-decision, iterative message-passing
decoder for Tanner-graph codes.

`bp-engine` is the layer that generalized-LDPC, generalized-LDLC, and
spatially-coupled LDPC implementations keep re-implementing: turn a Tanner
graph and a vector of channel log-likelihood ratios (LLRs) into a-posteriori
LLRs and hard decisions by passing messages between variable and check nodes
until the parity checks are satisfied or an iteration budget is spent. These
codes differ in how their graph is generated and how their messages are
corrected, not in the message-passing loop that consumes them.

Graph topology and deterministic neighbour generation come from
[`sgraph`](https://github.com/nanithefkuc/sgraph); `bp-engine` reuses its
`VarId`/`CheckId` node identifiers and `Binary`/`Weighted<F>` edge weights, but
owns the *resident message graph* — the edge-indexed forward (check→variable)
and inverse (variable→check) adjacency that carries a mutable LLR message per
edge, which `sgraph` neither needs nor exposes for its hard-decision erasure
peeling. Because it owns that message-buffer layout, it also owns the SIMD
kernels over it, selected at runtime through
[`simdispatch`](https://github.com/nanithefkuc/simdispatch). Wire formats,
matrix and degree-distribution design, protograph lifting, puncturing, rate
adaptation, and codec shells stay with the consumer.

The engine is soft-decision throughout. Where `sgraph`'s peeler answers
"known / unknown / retired" over an erasure channel, `bp-engine` answers "how
likely is each bit a one" over a soft channel (BI-AWGN, BSC), and reduces to
peeling only in the erasure limit. It is a decoder, not a codec: it never
constructs the code whose graph it decodes.

## Status

The binary decoder is implemented: resident two-CSR message graphs, flooding,
row-layered, shuffled, and windowed schedules, sum-product and corrected
min-sum checks, `f32`/`i8`/`i16` LLRs, and uniform/quasi-uniform channel
quantization. Decoder state is reusable and allocation-free after construction.
Flooding is the measured general-CSR default, and syndrome early termination
checks every second iteration by default with a per-decoder cadence override.
Runtime-dispatched integer kernels cover x86 SSE2/SSE4.1/AVX2, AArch64 NEON,
and WebAssembly `simd128`, with a portable scalar fallback. Independent decoder
states can decode a frame batch serially or through the optional Rayon path.

The non-binary domain accepts `sgraph::Weighted<F>` topology and length-`q`
log-reliability vectors. It provides exact WHT-domain sum-product, configurable
Extended Min-Sum truncation, and the same flooding, layered, shuffled, and
windowed schedule semantics. Its resident state is also allocation-free while
decoding; its vector inner loops remain separate from the binary hot path.

## Usage

The MSRV is Rust 1.89 (edition 2024).

`bp-engine` is distributed through git only; it is not published to
[crates.io](https://crates.io). It depends on `fgf`, `sgraph`, and `simdispatch`
by git, so depend on it the same way, and pin the same revisions across every crate
you use so cargo resolves one copy — neighbour generation feeds downstream wire
formats, so a floating dependency is a format-break risk.

```toml
[dependencies]
bp-engine = { git = "https://github.com/nanithefkuc/bp-engine" }
```

```rust
use bp_engine::{Decoder, MessageGraph, Schedule, SingleParity, decode_batch};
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

let channels = vec![
    vec![1.4, -0.2, 0.8, 1.7, 0.9],
    vec![0.7, 1.1, -0.4, 1.3, 0.6],
];
let mut decoders = (0..channels.len())
    .map(|_| {
        Decoder::new(
            graph.clone(),
            SingleParity::offset_min_sum(0.25),
            Schedule::Flooding,
            20,
        )
        .unwrap()
    })
    .collect::<Vec<_>>();
let outcomes = decode_batch(&mut decoders, &channels).unwrap();
println!("decoded {} frames", outcomes.len());
```

`decode_batch` preserves frame order and validates the whole batch before
changing any decoder. It uses a serial iterator without `parallel` and Rayon's
indexed parallel iterator with it; callers supply one decoder state per frame.

For GF(2^m), construct channel messages in stable field-element order and use a
weighted graph:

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
one `QaryMessage<F>` per variable. `NonBinaryAlgorithm::SumProduct` is exact.
`ExtendedMinSum { retained }` keeps the strongest `retained` symbols after each
max-plus convolution; `retained == q` is untruncated min-sum, not sum-product.

### Features

| Feature | Result |
| --- | --- |
| `std` (default) | Runtime CPU detection and process-wide backend caches in `simdispatch`/`fgf` |
| `simd` (default, implies `std`) | Runtime-dispatched binary LLR and field-coefficient kernels |
| `parallel` | frame-axis (batched-codeword) parallelism via `rayon`; off by default |
| `--no-default-features` | `no_std` + `alloc`, portable scalar kernels |
| `internals` | unstable implementation APIs, exempt from compatibility guarantees |

## Building

`bp-engine` builds on stable Rust (edition 2024, MSRV 1.89) with no extra
tooling or target-feature flags:

```sh
cargo build                        # default: std + simd
cargo build --no-default-features  # portable no_std + alloc
cargo test --all-features
```

## License

MIT.
