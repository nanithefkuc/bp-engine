# Optimizations

Ranked at the end by expected payoff ÷ implementation cost. Every entry names
the evidence. Evidence tags: **[pub]** = published number with a source; **[repo]**
= a measurement in this repository, cited by `file:line` or `BENCHMARKS.md`;
**[inf]** = inference from the above. Nothing here lands without a measured A/B
(I11); the entries are the hypotheses the benchmark suite tests, not results.

## The cost model, stated once

Belief propagation is **two sweeps over the edge set per iteration**, times the
iteration count. So there are exactly three levers:

1. **Cheapen the per-edge work** — min-sum instead of sum-product deletes a
   transcendental; the compressed check state deletes the `O(d²)` in the check
   node.
2. **Widen the per-edge work** — SIMD across lanes: `int8` saturating
   add/min/abs/sign, one register at a time, over a stride-1 message layout.
3. **Cut the iteration count** — layered scheduling roughly halves it; early
   termination stops the instant the syndrome clears.

Everything below is one of those three, or a rejection. The kernels are not
bandwidth-bound the way `fgf`'s single-buffer GF ops are (`fgf`'s GFNI `mul_add`
*lost* to AXPY because it was memory-bound, `fgf/.plans/notes/explored-and-rejected.md`
**[repo]**); BP's check node has real arithmetic intensity (compares, sign
products, a running two-minimum), so wider integer SIMD is expected to pay,
unlike a pure copy.

---

## 1. Min-sum instead of sum-product — delete the transcendental

**What.** Replace the check-node `φ(x) = −log tanh(x/2)` sum with `(∏ sign)·min`,
corrected by an offset (OMS) or scale (NMS).

**Evidence.** OMS/NMS cost ~0.1–0.5 dB versus SPA while removing the
transcendental entirely and the per-message table lookup with it [pub]
(Chen–Fossorier, DOI 10.1109/26.990903). Every high-throughput CPU decoder
surveyed runs min-sum, not SPA [pub] (srsRAN, AFF3CT, SherlockHsu; see
[`07-baselines.md`](07-baselines.md)).

**Do.** Default OMS; keep SPA compiled as the accuracy oracle and an exact opt-in
(Settled decision #2). `β` is a frozen `int8` constant (default 1), measured
against the BER curve (I4, I11).

---

## 2. Compressed check-node state — delete the O(d²)

**What.** A degree-`d` check must send each neighbour the min over the *other*
`d−1` magnitudes. Computed naively that is `O(d²)`. Track instead the two
smallest magnitudes `(min1, min2)`, the index `argmin1`, and the sign product:
each outgoing message is `min1` (or `min2` for the `argmin1` edge), times the
sign product with that edge's own sign removed. `O(d)`.

**Evidence.** Standard in every hardware and SIMD decoder [pub] (srsRAN's
check-node tracks exactly `(min, 2nd-min, argmin, sign-product)`; excerpt in the
baseline survey). The naive `O(d²)` form is retained only as the differential
oracle ([`03-algorithms.md`](03-algorithms.md) §2).

**Do.** This is the layout the SIMD check kernel operates on; design the message
buffer around it (I6) rather than bolting it on.

---

## 3. Vectorized `int8` kernels — widen the per-edge work

**What.** The variable sweep is a saturating add across a variable's incident
messages; the check sweep is `abs`, a running two-minimum, and a sign product.
All map to integer SIMD: `_mm256_adds_epi8`/`subs`, `_mm256_min_epi8`,
`_mm256_abs_epi8`, sign via `_mm256_sign_epi8` or `_mm256_xor_si256`, `int8`
clamp with `min/max` to `±MAX` and a blend for the `INFINITY` sentinel.

**Evidence.** SherlockHsu/5G-SIMD-LDPC on a Xeon Gold 6154, BG1 rate 5/6,
K = 8448: **62.34 Mbps (SSE4.1) → 130.23 Mbps (AVX2) → 223.29 Mbps (AVX-512)**
[pub] — near-linear scaling with lane width, exactly what an arithmetic-intensity
kernel should show. srsRAN's AVX2 kernel confirms the primitive set [pub]
(AGPLv3, **caution** — read, never transcribe).

**Do.** Two vectorization axes, chosen per code shape:
- **inter-frame** (AFF3CT): one lane per independent codeword. Best when a batch
  of frames is available; trivially data-parallel; the Phase 7 `rayon` path
  composes with it.
- **intra-frame** (srsRAN): lanes span a structured code's QC lifting size within
  one codeword. Lower latency; matches the layered schedule. Phase 9 for
  structured consumers.
Phase 5 ships the general (non-QC) intra-frame sweep over the message arrays;
the axis choice is a measured crossover (I11).

---

## 4. Layered scheduling — cut the iteration count

**What.** Process checks in layers, updating a-posteriori LLRs in place so a
later layer consumes the current one's output within the same iteration.

**Evidence.** ~2x fewer iterations to convergence [pub] (Hocevar, SiPS 2004;
Mansour–Shanbhag, DOI 10.1109/TVLSI.2003.817545). Halving iterations halves total
work directly.

**Cost.** Layered serializes the layers, so its SIMD parallelism is *within* a
layer, not across the whole codeword. On unstructured graphs the win is pure; on
QC codes it composes with intra-frame SIMD (item 3). Default for structured
graphs (Settled decision #4), flooding kept as the oracle.

---

## 5. Early termination — stop when the syndrome clears

**What.** After each iteration, compute the syndrome (are all checks satisfied by
the current hard decisions); stop immediately if so.

**Evidence.** At operating SNR most frames converge in a small fraction of
`max_iters`; the syndrome check is one XOR-reduction per check, `O(E)`, cheap
against a full iteration [inf from pub]. The single largest throughput win at low
noise.

**Do.** The syndrome is itself a SIMD reduction over the hard-decision bits;
compute it in the same layout. Cadence (every iteration vs every other) is a
Phase 6 crossover.

---

## 6. Message layout — stride-1, aligned, neutral padding

**What.** Store a node's edge messages contiguously and aligned to
`Backend::lane_bytes()`, padded with the neutral LLR (0), so each sweep runs a
whole register with no tail branch (I6).

**Evidence.** The `fgf` precedent: aligned, zero-padded, pitch-multiple layouts
buy a measured **1.23–1.40x** by letting kernels run to the pitch with no tail
mask [repo] (`fff/BENCHMARKS.md`; "Most SIMD bugs live in the tail",
`fff/src/kernel/tests.rs:9-10`). The forward/inverse two-CSR
([`02-architecture.md`](02-architecture.md)) makes both sweeps stride-1 in their
own order.

**Do.** Make alignment and neutral padding type invariants of `MessageGraph`,
enforced at build (I6), not conventions.

---

## Rejections

- **`f32` sum-product as the default.** Better BER, but the transcendental and
  the `4×` footprint sink throughput; every field decoder rejects it for the hot
  path. Kept as the oracle and an opt-in, not the default. [pub]
- **Intra-decode threading.** Message passing is a sequential graph iteration and
  the layered schedule's in-place updates create a read-after-write chain across
  layers; threading it fights the schedule. Parallelism is frame-axis only
  (Phase 7). [inf]
- **GFNI/crypto SIMD tier for LLRs.** GFNI accelerates GF(2^m) affine maps, of
  which min-sum has none; listing `V3GfniCrypto` in `BP_ENGINE_TIERS` would
  select an identical AVX2 kernel under a different name. Folded into `V3` (I7).
  Mirrors `fgf`'s finding that the stronger instruction does not always win. [inf]
- **Sub-`int8` (4-bit) messages.** Halve the footprint, but 4-bit uniform
  quantization is a documented error-floor cause [pub] (Zhang–Siegel); not worth
  it without the quasi-uniform machinery, and even then bandwidth is not the
  binding constraint here (arithmetic intensity is). Deferred behind a measured
  need.
- **AVX2 reduction of the compressed check state.** A 32-lane `(min1, min2)`
  reduction improved degree 256 by 66.5%, but the required hot-path selection
  regressed degree 16 by 13.0% and degree 128 by 22.4%. No current consumer has
  degree-256 checks, so the candidate was reverted. Construction-time selection
  may be reconsidered with a high-degree consumer. [repo] (`BENCHMARKS.md`,
  "Vectorized check-state reduction")

## Ranking (payoff ÷ cost)

| Rank | Optimization | Payoff | Cost | Phase |
| --- | --- | --- | --- | --- |
| 1 | Min-sum + OMS (delete transcendental) | high | low | 2 |
| 2 | Compressed check state (delete O(d²)) | high | low | 2 |
| 3 | Early termination | high | low | 2 |
| 4 | Layered schedule (halve iterations) | high | medium | 3 |
| 5 | `int8` SIMD kernels | high | high | 5 |
| 6 | Stride-1 aligned layout | medium | medium | 1/5 |
| 7 | Intra-frame QC SIMD | medium | high | 9 |

Ranks 1–6 are implemented and measured. Layered scheduling remains explicit
rather than default because its lower iteration count did not repay its
per-iteration regression on either measured graph. Rank 7 remains gated on a
structured consumer.
