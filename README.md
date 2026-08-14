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

Greenfield. Today the crate carries the scope boundary described above, the
kernel-owner lint posture, and the error model; the decoding surface — the
resident message graph, the schedules, and the SIMD message-passing kernels —
is not yet built. The crate deliberately claims no algorithm before the oracle
that checks it exists.

## Usage

The MSRV is Rust 1.89 (edition 2024).

`bp-engine` is distributed through git only; it is not published to
[crates.io](https://crates.io). It depends on `sgraph` and `simdispatch` by
git, so depend on it the same way, and pin the same revisions across every crate
you use so cargo resolves one copy — neighbour generation feeds downstream wire
formats, so a floating dependency is a format-break risk.

```toml
[dependencies]
bp-engine = { git = "https://github.com/nanithefkuc/bp-engine" }
```

### Features

| Feature | Result |
| --- | --- |
| `std` (default) | `simdispatch` runtime CPU detection and its process-wide backend cache |
| `simd` (default, implies `std`) | the crate's runtime-dispatched LLR message-passing kernels |
| `parallel` | frame-axis (batched-codeword) parallelism via `rayon`; off by default |
| `--no-default-features` | `no_std` + `alloc`, portable scalar kernels |
| `internals` | unstable implementation APIs, exempt from compatibility guarantees |

## Building

`bp-engine` builds on stable Rust (edition 2024, MSRV 1.89) with no extra
tooling or target-feature flags — its SIMD kernels are selected at runtime:

```sh
cargo build                        # default: std + simd
cargo build --no-default-features  # portable no_std + alloc
cargo test --all-features
```

## License

MIT.
