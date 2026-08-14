# Benchmarks and behavioural baselines

Measurements and frozen numerical policy for the decoder. Correctness fixtures
run in CI; throughput decisions require separate Criterion A/B measurements.

## Environment

- Date: 2026-08-14
- CPU: Intel Core Ultra 7 258V
- Host: `x86_64-unknown-linux-gnu`
- Rust: `rustc 1.93.0 (254b59607 2026-01-19)`, LLVM 21.1.8
- Commands:
  - `cargo test --test waterfall -- --nocapture`
  - `cargo test --test quantize -- --nocapture`
  - `SIMD_BACKEND=<scalar|v2|v3> cargo bench --all-features --bench decode -- wifi-648-oms-i8/<backend> --warm-up-time 1 --measurement-time 3 --sample-size 40`

## 802.11n rate-1/2 waterfall

Fixture: the IEEE 802.11n length-648, rate-1/2 QC-LDPC matrix (`Z = 27`),
all-zero transmission over BI-AWGN, flooding, 30 iterations, 16 deterministic
frames per point (10,368 decoded bits). The broad finite-sample gate follows
the published curve distributed with Studer's 802.11n LDPC simulator: SPA BER
at 1 dB must lie in `[0.005, 0.20]`, and at 3 dB below `0.01`.

| Eb/N0 | SPA BER | OMS BER (`β = 0.25`) | plain min-sum BER |
| ---: | ---: | ---: | ---: |
| 1 dB | 0.03376 | 0.06163 | 0.13522 |
| 2 dB | 0 | 0 | 0 |
| 3 dB | 0 | 0 | 0 |

At the sampled transition point, OMS reduces the min-sum-to-SPA BER gap from
0.10147 to 0.02787.

## Schedule iterations

Same standard code and OMS rule, eight deterministic 1 dB frames. Totals include
the 30-iteration budget on non-converged frames.

| Schedule | Total iterations | Mean iterations |
| --- | ---: | ---: |
| Flooding | 221 | 27.625 |
| Row-layered | 169 | 21.125 |
| Shuffled | 183 | 22.875 |

The coupled-chain fixture separately freezes schedule codeword equivalence and
windowed-layered behaviour. Every schedule's steady state is allocation-free.

## Fixed-point agreement

Same standard code, OMS, 16 deterministic frames per point. The seed domain is
separate from the SPA/OMS comparison above. Entries are bit-error counts over
10,368 decoded bits.

| Eb/N0 | `f32`, `β=0.25` | `i8`, scale 4, `β=1` | `i16`, scale 256, `β=64` |
| ---: | ---: | ---: | ---: |
| 1 dB | 816 | 864 | 878 |
| 2 dB | 94 | 0 | 85 |
| 3 dB | 0 | 0 | 0 |

The frozen waterfall tolerance is 128 bits (BER 0.01235) from `f32` at each
point. At 3 dB all three representations produce identical hard decisions on
every frame.

## Quasi-uniform floor stress

A deterministic high-reliability stress fixture drives the same code with 24
impulsive wrong-sign observations per frame. Correct observations have real LLR
`+100`; impulses have LLR `-30`. This is a quantizer error-floor regression, not
an AWGN performance prediction. Across 64 frames:

| Quantizer | Failed frames | FER |
| --- | ---: | ---: |
| Uniform | 36 | 0.5625 |
| Quasi-uniform | 2 | 0.03125 |

The fixture freezes the observed crossover: quasi-uniform spacing must remain
below uniform FER on this stress distribution.

## Frozen fixed-point policy

| Quantity | Value |
| --- | ---: |
| `i8::MAX` | 63 |
| `i8::INFINITY` | 127 |
| `i16::MAX` | 16,383 |
| `i16::INFINITY` | 32,767 |
| `i8` channel scale | 4 |
| `i16` channel scale | 256 |
| Quasi-uniform threshold | 16 |
| Quasi-uniform high-range spacing multiplier | 4 |
| `i8` OMS `β` | 1 |
| `i16` OMS `β` | 64 |
| `f32` OMS `β` | 0.25 |

`tests/quantize.rs` is the executable fixture. A policy change must update both
the exact encoded vector there and the measurements above.

## SIMD throughput

Fixture: the IEEE 802.11n length-648, rate-1/2 graph, all-zero finite `i8`
channel LLRs, OMS with `β = 1`, flooding, and ten iterations with early
termination disabled. Throughput counts edge updates. Scalar, V2, and V3 were
run in round-robin order three times; the table records the maximum Criterion
central estimate for each key, as required by the measurement policy.

| Backend | Lane bytes | Time | Throughput | Relative |
| --- | ---: | ---: | ---: | ---: |
| Scalar | 8 | 127.91 µs | 187.87 Melem/s | 1.000x |
| V2 (SSE4.1) | 16 | 117.92 µs | 203.78 Melem/s | 1.085x |
| V3 (AVX2) | 32 | 116.03 µs | 207.10 Melem/s | 1.102x |

The standard-code result is monotonic with lane width. Short check rows use the
scalar reference because their degree is below one SIMD vector; the measured
gain comes from stride-1 sentinel scans and the flooding variable sweep. The
wide compressed-check benchmark remains in `benches/decode.rs` for future
crossover tuning.
