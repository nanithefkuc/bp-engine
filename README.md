> [!WARNING]
> This library was made with the help of AI. Audit the code yourself, or with
> your own agent before using.

# bp-engine — Binary and Non-Binary Belief-Propagation Decoders

Soft-decision iterative belief-propagation decoders over [`fgraph`](https://crates.io/crates/fgraph)
Tanner graphs using [`softmetric`](https://crates.io/crates/softmetric) likelihood
representations and SIMD metric kernels, plus [`fgf`](https://crates.io/crates/fgf)
binary extension fields for `GF(2^m)` parity-check decoding.

The crate root carries `#![forbid(unsafe_code)]` and builds under `#![no_std]`
with `alloc`.

## Installation

The minimum supported Rust version is `1.93` (edition `2024`).

```toml
[dependencies]
bp-engine = "0.1.2"
fgraph = "0.1.0"
softmetric = "0.1.0"
fgf = "4.5.0"
```

### Features

| Feature | Default | Effect |
| --- | --- | --- |
| `std` | Yes | Runtime CPU detection via `fgf`, `fgraph`, and `softmetric` |
| `simd` | Yes | Implies `std`; enables SIMD metric kernels in dependencies |
| `simd512` | No | Implies `simd`; forwards AVX-512 feature opt-in to dependencies |
| `continuous` | No | Implies `std`; enables `bp_engine::continuous` Gaussian-mixture message passing |
| `parallel` | No | Implies `std`; enables Rayon-backed parallel batch decoding |
| `internals` | No | Visibility-only unstable verification and message-inspection helpers |

## Modules

| Module | Contents |
| --- | --- |
| `bp_engine` | `DecodeError`, `Schedule` (`Flooding`, `Layered`, `Shuffled`, `LayeredWindow`), `DecodeReport` |
| `bp_engine::binary` | Prepared `Decoder<'g, C>`, structurally reusable `Workspace<L>`, open `CheckNode<L>`, `SingleParity`, `SingleParityAlgorithm`, `OMS_BETA_*`, flat `decode_batch_into` / `decode_batch_par_into` |
| `bp_engine::nonbinary` | Prepared `Decoder<'g, F: BinaryField>`, `Workspace<F>`, `Algorithm`, `CheckPlan<F>`, `CheckScratch`, `sum_product_check`, `extended_min_sum_check` |
| `bp_engine::continuous` | *(feature `continuous`)* Prepared continuous GM-BP `Decoder<'g, C>`, `Workspace`, open `CheckNode` seam, `LinearPeriodicCheck`, `MixtureConfig`, `Gaussian`, `decode_batch_into` / `decode_batch_par_into` |

## Example

```rust
use bp_engine::binary::{Decoder, SingleParity};
use bp_engine::Schedule;
use fgraph::generate::ExplicitMatrix;
use fgraph::topology::TannerGraph;
use softmetric::llr::Llr;

let matrix = ExplicitMatrix::new(vec![0, 3], vec![0, 1, 2], 3).unwrap();
let graph = TannerGraph::from_explicit(&matrix).unwrap();
let decoder = Decoder::new(&graph, SingleParity::offset_min_sum(1.0), Schedule::Layered, 8).unwrap();
let mut workspace = decoder.workspace::<i8>().unwrap();

let channel = [12i8, -9i8, -11i8];
let mut hard = [0u8; 3];
let report = decoder.decode_into(&channel, &mut workspace, &mut hard).unwrap();
assert!(report.converged);
assert_eq!(hard, [0, 1, 1]);
assert!(<i8 as Llr>::INFINITY == 127);
```

## Benchmarks

See [`BENCHMARKS.md`](BENCHMARKS.md) for benchmark surfaces and measurement
methodology.

## License

MIT.
