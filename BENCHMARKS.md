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
  - `cargo test --test nonbinary_waterfall -- --nocapture`
  - `SIMD_BACKEND=<scalar|v1|v2|v3> cargo bench --all-features --bench decode -- <filter> --warm-up-time 1 --measurement-time <2|3> --sample-size <30|40>`
  - Filters: `wifi-648-oms-i8`, `kernel-crossover`, `check-state-layout`,
    `schedule-crossover`, and `syndrome-cadence`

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

## GF(256) non-binary waterfall

Fixture: Lab-STICC's K=64-bit, N=16-symbol, rate-1/2, degree-(2,4)
GF(256) code, all-zero transmission over binary-input AWGN, WHT sum-product,
flooding, ten iterations, and 128 deterministic frames per point (16,384 bits).
The matrix and published EMS curve are from the
[free Lab-STICC NB-LDPC database](https://labsticc.univ-ubs.fr/nb_ldpc/MatricesDir/GF256/K64/Dc4/1/).
Its coefficients use powers under polynomial `0x11D`; the fixture preserves
the published exponent labels under `fgf`'s AES field (`0x11B`). That field
convention changes both parity coefficients and the binary image. Together with
the finite sample, this requires the executable 50%-of-published tolerance.

| Eb/N0 | Published BER | Measured BER | Relative difference |
| ---: | ---: | ---: | ---: |
| 0 dB | 0.183630 | 0.130798 | -28.8% |
| 1 dB | 0.095026 | 0.059692 | -37.2% |
| 2 dB | 0.022572 | 0.013000 | -42.4% |
| 3 dB | 0.001461 | 0.001587 | +8.6% |

The four points strictly decrease and remain inside the published-curve
tolerance. WHT check messages are separately compared elementwise with naive
`O(q²)` field convolution; the waterfall is the loopy-code behavioural oracle.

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
run in round-robin order three times; every table in this section records the
maximum Criterion central estimate for each key.

| Backend | Lane bytes | Time | Throughput | Relative |
| --- | ---: | ---: | ---: | ---: |
| Scalar | 8 | 106.50 µs | 225.64 Melem/s | 1.000x |
| V2 (SSE4.1) | 16 | 94.859 µs | 253.32 Melem/s | 1.123x |
| V3 (AVX2) | 32 | 92.619 µs | 259.45 Melem/s | 1.150x |

The selected tuning does not regress the recorded pre-tuning gate:

| Backend | Pre-tuning | Selected | Change |
| --- | ---: | ---: | ---: |
| Scalar | 187.87 Melem/s | 225.64 Melem/s | +20.1% |
| V2 | 203.78 Melem/s | 253.32 Melem/s | +24.3% |
| V3 | 207.10 Melem/s | 259.45 Melem/s | +25.3% |

## Scalar-to-SIMD crossovers

The scalar and forced-SIMD twins use identical input and output buffers. The
forced twin bypasses only the production cutoff; byte-identical tests cover
every degree through 129 under each forced x86 backend.

| Backend | Boundary degree | Scalar | Forced SIMD | Relative | Selected cutoff |
| --- | ---: | ---: | ---: | ---: | ---: |
| V1 (SSE2) | 16 | 507.21 Melem/s | 534.28 Melem/s | 1.053x | 16 |
| V2 (SSE4.1) | 16 | 506.14 Melem/s | 577.72 Melem/s | 1.141x | 16 |
| V3 (AVX2) | 2 | 104.53 Melem/s | 107.67 Melem/s | 1.030x | 2 |

The isolated V2 kernel first showed a large win at degree 4, but applying that
cutoff to the complete standard-code decode reached 241.56 Melem/s versus
253.32 Melem/s with the degree-16 cutoff. The integrated result therefore wins
and retains 16 (1.049x). V3's degree-2 cutoff reached 259.45 Melem/s versus
257.09 Melem/s at the old degree-32 cutoff (1.009x). V1 begins at one complete
16-byte vector. NEON and `simd128` retain only the degree-0/1 correctness guard;
no corresponding hardware was available for host throughput measurements.

## Vectorized check-state reduction

An AVX2 candidate reduced 32 lane-local `(min1, min2)` pairs and sign parity,
then merged those pairs to the scalar check state. A separate implementation
was selected at degree 256 so ordinary LDPC degrees retained the existing
scalar reduction.

Command:

```text
taskset -c 2 env SIMD_BACKEND=v3 cargo bench --all-features --bench decode -- \
  'forced-v3/(16|128|256)' --warm-up-time 1 --measurement-time 2 --sample-size 30
```

Control and candidate were alternated for three runs each; the table records
the maximum central throughput estimate.

| Degree | Existing reduction | AVX2 reduction candidate | Candidate change |
| ---: | ---: | ---: | ---: |
| 16 | 518.84 Melem/s | 451.63 Melem/s | -13.0% |
| 128 | 1.222 Gelem/s | 948.01 Melem/s | -22.4% |
| 256 | 1.336 Gelem/s | 2.224 Gelem/s | +66.5% |

The degree-256 path wins substantially, but selecting it regressed the
operational degree range even when the scalar reduction ran. No current
consumer has degree-256 checks, so the candidate was reverted in full. A future
high-degree consumer would need construction-time kernel selection, not another
branch in every check update.

## Compressed check state

Both twins perform the same two sweeps and differ only in the argmin field:
`usize` in the wide twin, `u32` in the selected packed state. Tests compare
every output byte through degree 257.

| Degree | Wide state | Packed state | Relative |
| ---: | ---: | ---: | ---: |
| 6 | 250.96 Melem/s | 279.08 Melem/s | 1.112x |
| 64 | 804.96 Melem/s | 982.23 Melem/s | 1.220x |

The packed state won at every sampled degree (`6`, `16`, `32`, `64`, `256`)
and is the production representation.

## Flooding-to-layered crossover

Each frame performs ten iterations with early termination disabled. The QC
fixture is the standard graph above; the unstructured fixture has the same
variable/check counts and a deterministic irregular row layout. Layered uses
the in-place posterior fast path; flooding remains the general-CSR default.

| Backend | Graph | Flooding | Layered | Flooding / layered |
| --- | --- | ---: | ---: | ---: |
| V2 | 802.11n QC | 246.50 Melem/s | 149.18 Melem/s | 1.652x |
| V2 | Unstructured 648 | 209.62 Melem/s | 123.94 Melem/s | 1.691x |
| V3 | 802.11n QC | 257.57 Melem/s | 154.36 Melem/s | 1.669x |
| V3 | Unstructured 648 | 209.21 Melem/s | 125.13 Melem/s | 1.672x |

Layered still converges in fewer iterations on the behavioural fixture
(21.125 versus 27.625 mean iterations), but that does not repay its lower
per-iteration throughput on either measured graph shape. Callers may still
select it when convergence on their code dominates.

## Syndrome cadence

The twin decodes two iterations of the standard graph. Both paths always check
the final iteration; only the intermediate syndrome check differs. Tests freeze
identical converged state and hard decisions.

| Backend | Every iteration | Every other | Relative |
| --- | ---: | ---: | ---: |
| V2 | 75.667 µs | 71.354 µs | 1.060x |
| V3 | 74.883 µs | 70.559 µs | 1.061x |

The decoder therefore checks every second iteration by default. The public
`set_syndrome_cadence` control retains per-code override and a cadence larger
than the iteration budget remains safe because the final iteration is always
checked.

## Frame-axis parallel scaling

Fixture: 256 independent standard-code frames, finite `i8` channels, OMS with
`β = 1`, flooding, and ten iterations with early termination disabled. Each
frame owns a resident decoder. The `parallel` batch path ran inside fixed-size
Rayon pools; the one-thread row is the same Rayon implementation, not the
feature-off serial fallback. Throughput counts edge updates across the batch.
The table records the maximum Criterion central estimate from three runs.

Command:
`cargo bench --bench batch --all-features -- --warm-up-time 1 --measurement-time 3 --sample-size 40`.

| Threads | Time / 256 frames | Throughput | Scaling | Efficiency |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 24.831 ms | 247.74 Melem/s | 1.000x | 100.0% |
| 2 | 13.631 ms | 451.29 Melem/s | 1.822x | 91.1% |
| 4 | 7.4369 ms | 827.18 Melem/s | 3.339x | 83.5% |
| 8 | 5.2405 ms | 1.1739 Gelem/s | 4.738x | 59.2% |
| 16 | 5.3567 ms | 1.1484 Gelem/s | 4.636x | 29.0% |

This host saturates at eight threads; sixteen is 2.2% slower. The crate does
not clamp Rayon's pool because batch size and machine topology belong to the
caller. `parallel` remains default-off, and each individual frame stays serial.

## Binary-path isolation after non-binary decoding

Control: the unchanged `wifi-648-oms-i8/v3` benchmark, measured immediately
before and after the non-binary domain landed. Each side ran the same 40-sample
Criterion command three times; the table uses the maximum central throughput
estimate as required by the measurement policy.

Command:
`SIMD_BACKEND=v3 cargo bench --all-features --bench decode -- 'wifi-648-oms-i8/v3$' --warm-up-time 1 --measurement-time 3 --sample-size 40`.

| Build | Three central estimates | Maximum |
| --- | --- | ---: |
| Before | 245.68, 252.12, 249.83 Melem/s | 252.12 Melem/s |
| With non-binary domain | 236.95, 246.64, 253.36 Melem/s | 253.36 Melem/s |

The maximum changes by +0.49%, inside run-to-run noise and not a regression.
Binary message storage, dispatch, and inner loops are unchanged; the direct
`fgf` dependency is exercised only when constructing or running q-ary state.
