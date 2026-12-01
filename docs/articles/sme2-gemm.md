---
title: "Matrix Multiplication on Apple M4's SME2 Unit: From Outer Products to 1.6 TFLOP/s"
description: "Build an Apple M4 SME2 matrix multiplication from one outer-product tile to 1.6 TFLOP/s, with measured instruction throughput, cache blocking and packing."
date: 2026-10-12
series_part: 2
permalink: /articles/sme2-gemm.html
---
# Matrix multiplication on Apple M4's SME2 unit: from outer products to 1.6 TFLOP/s

*Measured on an Apple M4 Max, one thread unless stated. The code is in
[hpc-math-core](https://github.com/vdeviatkov/hpc-math-core). The kernel
starts from the CPU SIMD kernel of [part 1](simd-gemm.md).*

> **Matrix multiplication, from SIMD to Tensor Cores** · 1. [SIMD on CPU cores](simd-gemm.md) · **2. The SME2 matrix unit** (this article) · 3. [Cache-set conflicts](sme2-cache-associativity.md) · 4. [GPUs: CUDA and Metal](gpu-gemm.md) · 5. [Low-precision formats](lowp-gemm.md)

Apple M4 exposes its matrix unit through Arm's Scalable Matrix Extension
(SME2). This article builds a single-precision matrix multiplication
(GEMM) for that unit, from a single outer-product instruction to a blocked,
packed kernel. Each step is measured against the unit's throughput and
the memory hierarchy that supplies it.

**Key results**

- The SME unit completes one 16 × 16 FP32 outer product per cycle with a
  4-cycle latency: **1.96 TFLOP/s peak, reachable only with all four
  accumulator tiles**. There is one unit per P-core cluster, not per core.
- Three steps after a one-tile baseline take the kernel from **475 to
  1,645 GFLOP/s**, 84% of peak: all four tiles, GotoBLAS cache blocking,
  and packed B.
- That is **91–100% of Apple Accelerate** on one core for N ≥ 1024, and
  ahead of Arm KleidiAI at N = 4096 (1,600 against 1,099 GFLOP/s).
- With both SME units, **3.49 TFLOP/s FP32 at N = 4096**, 110% of
  Accelerate on all cores. It takes 8 threads, because macOS can't pin
  threads to clusters.

## How the matrix unit works

A conventional SIMD GEMM builds C one row segment at a time. (Part 1's
register tile is several row segments, 6 × 16 values on NEON, built from
24 vector FMAs per k step.) SME2 builds it one square block at a time:

```text
Conventional SIMD GEMM (NEON)         SME2 outer-product GEMM

  A(i,k)       scalar of A            A(i..i+15, k)   column of A, 16 values
    ×                                   ×
  B(k,j..j+3)  row of B, 4 values     B(k, j..j+15)   row of B, 16 values
    │                                   │
    ▼                                   ▼
  vector FMA                          FMOPA
    │                                   │
    ▼                                   ▼
  C(i,j..j+3)  one row segment        16 × 16 accumulator tile in ZA
    │                                   │
    ▼                                   ▼
  4 multiply-adds                     256 multiply-adds
```

One FMOPA multiplies every element of a column vector `a` by every element
of a row vector `b`, and adds each product into its own accumulator:

```text
                b[0]          b[1]         …    b[15]
       a[0]  [ +a[0]·b[0]    +a[0]·b[1]    …    +a[0]·b[15]  ]
       a[1]  [ +a[1]·b[0]    +a[1]·b[1]    …    +a[1]·b[15]  ]
        …    [     …             …         …        …        ]
       a[15] [ +a[15]·b[0]   +a[15]·b[1]   …    +a[15]·b[15] ]

       32 values loaded → 256 multiply-adds: each value is used 16 times
```

Repeat this for k = 0 … K−1, with `a` from column k of A and `b` from row k
of B, and the tile holds a finished 16 × 16 block of C.

**Why one tile isn't enough.** Each FMOPA reads its tile and writes it
back, so the next FMOPA on the same tile has to wait 4 cycles for the
previous result. The unit itself can start a new FMOPA every cycle. With
one tile it sits idle three cycles out of four. With four independent
tiles, there's always one whose result is ready:

```text
cycle        1   2   3   4   5   6   7   8
one tile     T0  ·   ·   ·   T0  ·   ·   ·     1 FMOPA / 4 cycles: 25% of peak
four tiles   T0  T1  T2  T3  T0  T1  T2  T3    1 FMOPA / cycle: peak
```

ZA holds exactly four FP32 tiles. The kernel arranges them as a 1 × 4 row
covering a 16 × 64 block of C. That has a second benefit: one loaded A
vector feeds all four FMOPAs, so a k step loads 5 vectors for 4 FMOPAs
instead of 8. Everything after this is about keeping those four tiles fed:
the caches, the TLBs, and the layout of A and B in memory.

## The machine

The test machine is a 16-core M4 Max: 12 performance cores in two clusters
of six, plus four efficiency cores. The table combines macOS-reported properties of a
performance core (`sysctl hw`) with direct measurements:

| | Size | Load latency, cycles | Source |
|---|---|--:|---|
| P-core clock | 3.94–3.99 GHz | | measured |
| Cache line | 128 B | | sysctl |
| Page | 16 KiB | | sysctl |
| L1 data cache, per core | 128 KiB | 3 | sysctl, measured |
| L2 cache, per 6-core cluster | 16 MiB | 26–27 | sysctl, measured |
| System-level cache | | ~150 (32 MiB working set) | measured |
| DRAM | 64 GB | 380–440 | measured |
| First-level data TLB | 128 entries = 2 MiB | +14 on a miss | measured |
| Second-level TLB | 3,072 entries = 48 MiB | +39 for a page walk | measured |
| SME streaming vector length | 512 bits = 16 FP32 | | sysctl |

macOS reports neither the clock nor the TLBs, so both are measured. A chain
of dependent integer adds runs at exactly one add per cycle, which gives
the clock. Latencies come from a dependent pointer chase in random order
([`cache_chase`](https://github.com/vdeviatkov/hpc-math-core/blob/main/benchmarks/experiments/cache_chase.cpp)),
which defeats the prefetcher. The TLB sizes come from the same chase with
one line per page, compared against the same lines packed densely: latency
starts rising at 136 pages (128 entries) and jumps again between 3,072 and
3,328 pages. Method and raw data:
[machine measurements](https://github.com/vdeviatkov/hpc-math-core/tree/main/docs/experiments/sme2-machine).

### The SME unit

SME instructions don't run in the CPU core's own vector pipelines. They run
on a matrix unit shared by a cluster, which the core drives in a separate
*streaming mode*. A loop of outer-product instructions (`FMOPA`) on
constant inputs, with no memory traffic
([`sme_fmopa`](https://github.com/vdeviatkov/hpc-math-core/blob/main/benchmarks/experiments/sme_fmopa.cpp)),
measures it directly:

| | Accumulator tiles in use | Cycles per FMOPA | GFLOP/s |
|---|--:|--:|--:|
| FP32 (16 × 16 tile, 512 flops per FMOPA) | 1 | 4.09 | 494 |
| | 2 | 2.04 | 990 |
| | 4 | 1.03 | **1,963** |
| FP64 (8 × 8 tile, 128 flops per FMOPA) | 1 | 4.09 | 124 |
| | 4 | 1.01 | **500** |
| | 8 | 1.02 | 497 |

This is the timeline above, measured. An FMOPA's result is ready for the
next FMOPA on the same tile after **4 cycles**, and the unit accepts **one
new FMOPA per cycle**. At 1.03 cycles per FMOPA with four tiles and 512
FP32 flops each, that's 1.96 TFLOP/s. One tile runs at a quarter of peak,
two at half, and four fill the pipeline. FP64 has the same issue rate with
a quarter of the work per instruction.

Running the same loop on several threads shows how the unit is shared:

| Threads | 1 | 2 | 4 | 6 | 8 | 12 |
|---|--:|--:|--:|--:|--:|--:|
| Total GFLOP/s | 1,963 | 1,954 | 2,830 | 3,912 | 4,007 | 4,203 |

Two threads that land on the same cluster get no more than one, because
they share its SME unit. Spread across both performance clusters, the total
approaches twice the single-thread figure (3,912 with 6 threads, 4,007 with
8). With 12 threads it reaches 4,203, 7% above two units' worth, because
the efficiency cluster has an SME unit too. Run at background QoS, which
macOS keeps on the four efficiency cores (1.66 GHz), the same loop measures
180–265 GFLOP/s FP32 in total
([data](https://github.com/vdeviatkov/hpc-math-core/blob/main/docs/experiments/sme2-machine/fmopa_ecores.csv)),
about the 277 GFLOP/s the 12-thread run gains over two P-cluster units
(2 × 1,963). Within one cluster, a second thread adds nothing.

## Outer products instead of dot products

The kernel's basic operation is an outer product: each value of a column
segment of A multiplies every value of a row segment of B.

```text
ZA[t][r][c] += a[r] * b[c]          for r, c in 0..15
```

One FP32 FMOPA updates 256 sums, or 512 flops, compared with eight flops
for a four-lane NEON FMA. Repeating it over k produces one 16 × 16 block
of C.

ZA holds 64 × 64 bytes: four 16 × 16 FP32 tiles, or eight 8 × 8 FP64
tiles. Streaming mode comes with rules a kernel has to design around:

- **No gather loads.** A column of a row-major A isn't contiguous, and
  streaming mode can't gather it, so A has to be rearranged before the
  kernel reads it.
- **Mode switches cost time.** Entering and leaving streaming mode
  (`smstart`, `smstop`) saves and restores state, so the switch belongs
  around large blocks of work, not inside loops.
- **ZA is shared state.** A function that uses ZA without declaring it
  makes the compiler save and restore ZA around every call (below, this
  costs 5×).

In C++, Clang's ACLE intrinsics express all of this:
`__arm_locally_streaming` makes a function enter and leave streaming mode,
`__arm_new("za")` gives it fresh ZA state, and `svmopa_za32_m(tile, pg, pg,
a, b)` is one FMOPA.

### What peak demands from memory

One step of the kernel built below loads one A vector and four B vectors
(320 bytes) and issues four FMOPAs (2,048 flops), so 6.4 flops per byte.
At one FMOPA per cycle that's **80 bytes of operands every cycle**, about
315 GB/s, from wherever the operands live. The rest of this article is
about keeping that traffic in a cache close enough to deliver it.

## Step 1: one accumulator tile — 475 GFLOP/s

The simplest SME GEMM accumulates each 16 × 16 block of C in one tile:

```text
for each 16-column block j of C:
    for each 16-row block i of C:
        zero tile 0
        for k in 0 .. K-1:
            a = A[i .. i+15, k]        // contiguous after packing A, see step 4
            b = B[k, j .. j+15]        // contiguous in row-major B
            FMOPA tile 0 += a ⊗ b
        store tile 0 to C[i .. i+15, j .. j+15]
```

It peaks at **475 GFLOP/s** (N = 1024), 96% of the 494 GFLOP/s that a
single dependent FMOPA chain allows. The kernel is entirely latency bound:
every FMOPA waits for the previous one on the same tile, while three
quarters of the unit's issue slots stay empty.

Code: [`gemm_sme_1tile`](https://github.com/vdeviatkov/hpc-math-core/blob/c0e9ac67e53a21632f342b3bcdb2dd319901c296/src/gemm/sme.hpp#L855-L858), the 1 × 1 shape of the
shared [`macro_kernel`](https://github.com/vdeviatkov/hpc-math-core/blob/c0e9ac67e53a21632f342b3bcdb2dd319901c296/src/gemm/sme.hpp#L699-L725), run once over the whole
problem.

## Step 2: all four tiles — 1,528 GFLOP/s

Four tiles accumulate a 16 × 64 block of C as a row of four 16 × 16 tiles.
Each step loads one A vector and four B vectors and issues four independent
FMOPAs:

```cpp
// C(16 × 64) += A strip (16 × kc) · B strip (kc × 64) in the four FP32 ZA tiles,
// on the M4's 512-bit vectors (16 FP32 lanes), for full strips.
void k_loop_1x4(const float* a_strip, const float* b_strip, std::int64_t ldb, std::int64_t kc)
    __arm_streaming __arm_inout("za") {
    const svbool_t  all  = svptrue_b32();   // every lane, one vector
    const svcount_t all2 = svptrue_c32();   // every lane, two-vector loads
    for (std::int64_t k = 0; k < kc; ++k) {
        const svfloat32_t   a  = svld1(all, a_strip + k * 16);           // A rows 0-15
        const svfloat32x2_t b0 = svld1_x2(all2, b_strip + k * ldb);       // B columns 0-31, one instruction
        const svfloat32x2_t b1 = svld1_x2(all2, b_strip + k * ldb + 32);  // B columns 32-63
        svmopa_za32_m(0, all, all, a, svget2(b0, 0));   // tile 0: C columns 0-15
        svmopa_za32_m(1, all, all, a, svget2(b0, 1));   // tile 1: C columns 16-31
        svmopa_za32_m(2, all, all, a, svget2(b1, 0));   // tile 2: C columns 32-47
        svmopa_za32_m(3, all, all, a, svget2(b1, 1));   // tile 3: C columns 48-63
    }
}
```

(In the source, [`outer_step`](https://github.com/vdeviatkov/hpc-math-core/blob/c0e9ac67e53a21632f342b3bcdb2dd319901c296/src/gemm/sme.hpp#L618-L626) generates this pattern
for any R × V tile shape, loading vectors two at a time with SME2's multi-vector loads. For
1 × 4 it compiles to the loop above.)

Four independent chains fill the FMOPA pipeline, and the A vector now
feeds four FMOPAs instead of one. Code: [`gemm_sme_tiles`](https://github.com/vdeviatkov/hpc-math-core/blob/c0e9ac67e53a21632f342b3bcdb2dd319901c296/src/gemm/sme.hpp#L865-L868) and its
[`macro_kernel`](https://github.com/vdeviatkov/hpc-math-core/blob/c0e9ac67e53a21632f342b3bcdb2dd319901c296/src/gemm/sme.hpp#L699-L725).

**Why 1 × 4.** The balanced 2 × 2 (a 32 × 32 block) loads fewer vectors,
2 + 2 per four FMOPAs, yet it measures slower. In the complete kernel 1 × 4
leads it by 7.3% at N = 1024 and 2.9% at 4096, and the tall 4 × 1 is 8–14%
behind both. On cache-resident operands every shape runs the FMOPA loop at
99–100% of peak, so the difference is in moving data around the loop, not
in the outer products
([docs/kernels/sme.md](https://github.com/vdeviatkov/hpc-math-core/blob/main/docs/kernels/sme.md)).
FP64 uses 1 × 4 too: an 8 × 32 block of C in four of its eight tiles, which
is enough to fill the pipeline and 0.4–3.7% faster than the 8-tile 2 × 4.

| N | 256 | 512 | 1024 | 2048 | 4000 | 4096 |
|---|--:|--:|--:|--:|--:|--:|
| one tile, GFLOP/s | 393 | 471 | **475** | 208 | 126 | 131 |
| four tiles, GFLOP/s | 917 | 1,299 | **1,528** | 701 | 367 | 389 |

![Four SME2 kernels: one tile, all tiles, cache blocking, packed B](assets/sme2-ladder.svg)

The gain is 2.3–3.2×, but from N = 2048 both kernels collapse. Without
blocking, every 64-column strip of B is streamed against all of A, so all
of A (16 MiB at N = 2048) is read again for every strip and no longer
stays in the 16 MiB L2. The kernel needs a structure that limits what each
loop touches.

## Step 3: GotoBLAS blocking — 1,562 GFLOP/s at N = 4000

Kazushige Goto's design, used by GotoBLAS, OpenBLAS, BLIS and most vendor
libraries ([Goto and van de Geijn,
2008](https://dl.acm.org/doi/10.1145/1356052.1356053)), splits the
multiplication into blocks sized for each level of the memory hierarchy,
and orders the loops so that each block is reused many times while it's
cached:

```text
for jc in 0 .. N step Nc:                  Nc = 4096 columns of B and C (FP32 sizes)
  for pc in 0 .. K step Kc:                Kc = 2048
    B panel = B[pc .. pc+Kc, jc .. jc+Nc]  (32 MiB, FP32)
    for ic in 0 .. M step Mc:              Mc = 1024 (FP64: 512)
      A block = A[ic .. ic+Mc, pc .. pc+Kc] (8 MiB)
      macro-kernel (streaming mode):
        for jr in 0 .. Nc step 64:         one B strip, Kc × 64 = 512 KiB
          for ir in 0 .. Mc step 16:       one A strip, 16 × Kc = 128 KiB
            load C[ic+ir .. +16, jc+jr .. +64] into ZA (or zero it when pc = 0)
            for k in 0 .. Kc-1:  4 FMOPAs  (the step-2 micro-kernel)
            store ZA to C
```

Code: [`blocked_driver`](https://github.com/vdeviatkov/hpc-math-core/blob/c0e9ac67e53a21632f342b3bcdb2dd319901c296/src/gemm/sme.hpp#L746-L830), shared by `gemm_sme_blocked`,
`gemm_sme` and `gemm_sme_mt`.

A macro-kernel runs the micro-kernel repeatedly to compute a larger block
of C. For the measured FP32 configuration on the M4, with full-sized
blocks:

| Level | Computes |
|---|---|
| Micro-kernel | A 16 × 64 C tile, accumulating over the current K block (up to 2,048 steps) |
| Macro-kernel | A 1024 × 4096 C block by visiting those tiles, for one K block |
| GEMM driver | The entire matrix, including packing and accumulation across K blocks |

The macro-kernel decides **reuse between tiles**; the micro-kernel decides
**loads and arithmetic within one tile**. Edge blocks can be smaller than
the sizes above.

In `sme.hpp`, the micro-kernel is [`outer_step()`](https://github.com/vdeviatkov/hpc-math-core/blob/c0e9ac67e53a21632f342b3bcdb2dd319901c296/src/gemm/sme.hpp#L618-L626), an
always-inlined helper that shares
[`macro_kernel()`](https://github.com/vdeviatkov/hpc-math-core/blob/c0e9ac67e53a21632f342b3bcdb2dd319901c296/src/gemm/sme.hpp#L699-L725)'s ZA state, so it compiles into the
macro-kernel's k loop instead of being called. The macro-kernel enters
streaming mode, owns ZA, and processes many C tiles before leaving
streaming mode. Here it is in full:

```cpp
template <typename T, int R, int V>
__arm_locally_streaming __arm_new("za")   // enters streaming mode, gets fresh ZA state
void macro_kernel(const sme_word_t<T>* __restrict Ap, const sme_word_t<T>* __restrict B, std::int64_t b_step,
                  std::int64_t ldb, sme_out_t<T>* __restrict C, std::int64_t ldc, std::int64_t mc,
                  std::int64_t nc, std::int64_t kw, bool accumulate) {
    using W   = sme_word_t<T>;
    using Out = sme_out_t<T>;
    static_assert(check_shape<T, R, V>());
    const std::int64_t s = lanes<W>(), mr = R * s, nr = V * s;
    for (std::int64_t jr = 0; jr < nc; jr += nr) {              // one B strip ...
        const std::int64_t cols = std::min(nr, nc - jr);
        const W* b_strip        = B + jr * b_step;
        for (std::int64_t ir = 0; ir < mc; ir += mr) {          // ... against every A strip
            const std::int64_t rows = std::min(mr, mc - ir);
            const W* a_strip        = Ap + ir * kw;
            Out* c                  = C + ir * ldc + jr;
            if (accumulate)
                move_c<Out, R, V, true>(c, ldc, s, rows, cols); // C into ZA
            else
                svzero_za();
            for (std::int64_t k = 0; k < kw; ++k)
                outer_step<T, R, V>(a_strip + k * mr, b_strip + k * ldb, s, cols);
            move_c<Out, R, V, false>(c, ldc, s, rows, cols);    // ZA to C
        }
    }
}
```

Each loop level holds one operand fixed while the levels inside it reuse
it:

| Loop | Iterations at N = 4096 | Held fixed | Size | Reused by | Lives in |
|---|--:|---|--:|---|---|
| `k` | 2,048 | C micro-tile | 4 KiB | every k step | ZA |
| `ir` | 64 | B strip | 512 KiB = 32 pages | 64 A strips | L2 |
| `jr` | 64 | A block | 8 MiB = 512 pages | 64 B strips | L2 |
| `ic` | 4 | B panel | 32 MiB = 2,048 pages | 4 A blocks | system cache and DRAM |
| `pc` | 2 | (splits K) | | | |
| `jc` | 1 | (splits N) | | | |

The order of the loops matters:

- **`k` innermost** keeps C in ZA for 2,048 steps, so C crosses memory once
  per `pc` block instead of once per step.
- **`ir` inside `jr`** lets one B strip, fetched from beyond L2 once, serve
  64 A strips in a row. The A block has to stay in L2 between B strips; at
  8 MiB it takes half of it. The next subsection explains this order.
- **`ic` inside `pc`** means each B panel is packed once and serves every A
  block. A is the operand that gets repacked more often: each element of A
  is packed `N / Nc` times, each element of B once.
- **A large `Kc`** spreads the cost of moving C in and out of ZA over more
  steps, and **`Nc`** limits the size of the B panel. The panel doesn't fit
  in L2 and doesn't need to; only the current strip does.

### Why put the B-strip loop outside the A-strip loop?

The 8 MiB A block fits in the 16 MiB L2; the 32 MiB B panel does not.
Visiting B strips in the outer loop lets one 512 KiB strip serve all 64 A
strips before moving on. Each new B strip revisits the A block, which is
intended to remain in L2.

Reversing the loops would scan the entire 32 MiB B panel for each A strip,
exceeding L2 capacity before the next reuse. This is a cache-capacity
argument, not a measured comparison of the two orders. Associativity,
C traffic and other workloads also affect residency.

The outer driver makes a separate decision: `ic` sits inside `pc`, so one
packed B panel serves every row block of A. The packed copy can be reused
even when it no longer resides in L2. The SIMD driver has different
working sets and uses an
[i-first traversal](simd-gemm.md#cache-blocks-measured-too).

This follows GotoBLAS's A-resident, B-streamed arrangement, with B-strip
reuse moved from L1 to L2. The measurements suggest the SME unit reads
through the P-cluster's L2; Apple does not document that datapath.
[Part 3](sme2-cache-associativity.md) provides further evidence: conflicts
appear at roughly 600 rows per B strip, far above the eight rows that
fit in one L1 set.

The core's TLBs also affect packing. A B strip occupies 32 pages, within
the 128-entry first-level TLB. The A block (512 pages) and FP32 B panel
(2,048 pages) fit in the 3,072-entry second-level TLB. The FP64 B panel
occupies 4,096 pages and exceeds it.

| N | 256 | 512 | 1024 | 2048 | 4000 | 4096 |
|---|--:|--:|--:|--:|--:|--:|
| four tiles, GFLOP/s | 917 | 1,299 | 1,528 | 701 | 367 | 389 |
| + blocking, GFLOP/s | 938 | 1,298 | 1,541 | 665 | **1,562** | 516 |

Blocking holds throughput up at N = 4000 (4.3× over unblocked) but leaves
holes at exactly N = 2048 and N = 4096. Those gaps are caused by B's layout, addressed in the next step.

### Choosing the block sizes

The obvious alternative uses L2 the other way round: keep the **B panel**
resident and pass small A blocks through it. That means Mc = 128 and
Kc = 1024, a 16 MiB B panel (the whole L2) and 512 KiB A blocks. Each B
strip is then reused by only 8 A strips before the next one is needed, and
the panel, which competes with A and C for the same 16 MiB, keeps partly
falling out.

A sweep of the complete kernel (step 4 below), with Mc, Kc and Nc as
run-time arguments, configurations in round-robin order and the median of
3 at N = 4096 and Nc = 4096
([`sme_block_sweep`](https://github.com/vdeviatkov/hpc-math-core/blob/main/benchmarks/experiments/sme_block_sweep.cpp)),
shows where the optimum is:

| GFLOP/s by Mc (rows), Kc (depth) | Kc = 1024 | 2048 | 4096 |
|---|--:|--:|--:|
| Mc = 128 (B panel resident) | 1,404 | | |
| 256 | 1,428 | 1,509 | 1,564 |
| 512 | 1,453 | 1,573 | **1,584** |
| 1024 | 1,474 | 1,565 | 1,494 |
| 2048 | 1,471 | 1,462 | 1,276 |

The best shape for each A-block size (Mc × Kc × 4 bytes) improves up to
8 MiB and falls off at 16 MiB, the size of L2. Two 8 MiB shapes lead,
512 × 4096 and 1024 × 2048, 1.3% apart. Compiled in with the six leading
blocks and interleaved (5 repetitions), 1024 × 2048 is within 0.6% of the
best at N = 512, 1024 and 4096 (1,598 GFLOP/s at N = 4096 against 1,607
for 512 × 4096), and it's the default. FP64 elements are twice as large,
so FP64 uses Mc = 512 for the same 8 MiB A block. Against the B-resident
sizing, the default is 11% faster at N = 4096 and 4% at 2048 in FP32, and
7% and 3% in FP64.

Choosing the blocks per call from M, N and K gains nothing measurable for
square matrices here: with the blocks compiled in, the best block for each
N is within 0.6% of the fixed set, so `gemm_sme` keeps it. The sweep only
covered square matrices; strongly non-square shapes may have optima further
away
([data](https://github.com/vdeviatkov/hpc-math-core/blob/main/docs/experiments/sme2-gemm/README.md)).

## Step 4: packing A and B — 1,645 GFLOP/s, no cliff

Both operands are copied into **strips**: narrow blocks laid out so that
each step of the micro-kernel reads one contiguous run of memory. A is
packed in every kernel from step 1 on, because SME can't load it any other
way; what this step adds is packing B. This section summarises why each
operand needs it. Part 3 of this series,
[*A power-of-two stride cuts SME2 GEMM throughput by two thirds*](sme2-cache-associativity.md),
takes the B strips apart in detail: how their rows map to cache sets, where
the conflicts happen, and what packing them costs and saves.

### Packing A: a transpose

FMOPA needs a 16-element column segment of A as one contiguous vector. In
row-major A those 16 values are a full row apart, and streaming mode has no
gather. So before the macro-kernel runs, each A block is copied into
**strips**: 16 rows of the block, stored column by column, so that step k
of the micro-kernel reads 16 contiguous floats (64 bytes):

```text
strip[k * 16 + r] = A(i0 + r, pc + k)      r in 0..15, k in 0..Kc-1
```

The copy is a transpose. It's done with NEON 4 × 4 in-register transposes
(`vtrn1q_u32`, `vtrn2q_u32`, then swapping 64-bit halves with
`vcombine_u32`, on the raw bits), which doubled packing bandwidth over a
scalar loop and made the whole GEMM about 10% faster
([`pack_a`](https://github.com/vdeviatkov/hpc-math-core/blob/c0e9ac67e53a21632f342b3bcdb2dd319901c296/src/gemm/sme.hpp#L482-L504),
[`transpose_words`](https://github.com/vdeviatkov/hpc-math-core/blob/c0e9ac67e53a21632f342b3bcdb2dd319901c296/src/gemm/sme.hpp#L452-L475)).
Packing runs before the macro-kernel enters streaming mode, in the core's
own NEON pipes. The SME unit only ever sees packed data, and the mode
switch happens once per 1024 × 2048 × 4096 block.

### Packing B: control over the stride

B's 64-element row segments are already contiguous, so the kernel can read
B in place. But consecutive rows of a strip are then `N × 4` bytes apart:
16 KiB at N = 4096, 8 KiB at N = 2048. At a power-of-two stride like that,
the 2,048 rows of a strip appear to compete for a handful of L2 cache sets
(part 3) and evict each other before the next A strip reuses them.
Throughput falls to a third at N = 4096 (516 GFLOP/s) and to under half at
N = 2048 (665). Packing copies each strip into 2,048 contiguous 256-byte
rows, which fill all sets evenly whatever N is
([`pack_b`](https://github.com/vdeviatkov/hpc-math-core/blob/c0e9ac67e53a21632f342b3bcdb2dd319901c296/src/gemm/sme.hpp#L544-L567); `gemm_sme` is
[`blocked_driver`](https://github.com/vdeviatkov/hpc-math-core/blob/c0e9ac67e53a21632f342b3bcdb2dd319901c296/src/gemm/sme.hpp#L746-L830) with `PackB = true`).
[Part 3](sme2-cache-associativity.md) traces that cliff in detail.

| N | 256 | 512 | 1024 | 2048 | 4000 | 4096 |
|---|--:|--:|--:|--:|--:|--:|
| blocking, B in place, GFLOP/s | 938 | 1,298 | 1,541 | 665 | 1,562 | 516 |
| blocking, B packed, GFLOP/s | 768 | **1,332** | **1,580** | **1,582** | **1,645** | **1,616** |

FP64, B packed: 320 / 409 / 442 / 428 / 433 / 425 GFLOP/s at the same
sizes (one run, median of 3,
[data](https://github.com/vdeviatkov/hpc-math-core/blob/main/docs/experiments/sme2-gemm/ladder.json)).

### What packing costs

At N = 4096 the two copies take about 10% of the call (3.8 ms for A and
4.9 ms for B, of 91 ms), and the compute takes the same 82 ms whatever B's
original stride was; [part 3](sme2-cache-associativity.md#fix-2-pack-b-and-why-it-wins)
times each phase. At small N the copy shows: below N = 1024 the unpacked
kernels are faster (938 against 768 GFLOP/s at N = 256), because the whole
problem fits in L2 anyway.

## Step 5: both SME units — 3.5 TFLOP/s

Code: `gemm_sme_mt` is [`blocked_driver`](https://github.com/vdeviatkov/hpc-math-core/blob/c0e9ac67e53a21632f342b3bcdb2dd319901c296/src/gemm/sme.hpp#L746-L830) run on
several threads.

Everything above runs on one thread, so it uses one SME unit. The M4 Max
has two, one per P-cluster of six P-cores
(`sysctl hw.perflevel0.cpusperl2` = 6), and every core of a cluster sends
its SME instructions to the same unit. `gemm_sme_mt` spreads `gemm_sme`'s
blocking over several threads, the way multi-threaded GotoBLAS does:

- For each B panel, every thread packs a share of its strips into one
  shared buffer.
- After a barrier, threads take chunks of rows of A from an atomic counter,
  pack them into their own A buffer and run the same macro-kernel.
- A second barrier keeps the panel intact until the last chunk is done.

In outline, this is the `worker` lambda of
[`blocked_driver`](https://github.com/vdeviatkov/hpc-math-core/blob/c0e9ac67e53a21632f342b3bcdb2dd319901c296/src/gemm/sme.hpp#L746-L830); the claim on the atomic counter
is the whole load balancer:

```text
before the threads start:
    chunk   = about M / (4 · threads) rows, a whole number of 16-row micro-tiles
    next[p] = one atomic counter per (jc, pc) pass p, starting at 0

each thread, for each pass (jc, pc):
    pack every team-th strip of the B panel into the shared buffer
    barrier                                  the whole panel is packed
    loop:
        c = next[p].fetch_add(1)             claim the next chunk of rows
        stop when c ≥ ⌈M / chunk⌉
        pack A rows [c·chunk, (c+1)·chunk) into this thread's own buffer
        macro_kernel on those rows and the shared B panel
    barrier                                  nobody still reads the panel
```

**Two threads would be enough, if they landed on different clusters.** One
thread already drives a unit at 1,592 GFLOP/s, and a second thread on the
same cluster only shares that unit. But macOS can't pin a thread to a
cluster: Apple Silicon doesn't support the thread-affinity API, and
placement is up to the scheduler, which in these runs kept short-lived
threads on one cluster. Measured, GFLOP/s, wall clock, median of 3
([data](https://github.com/vdeviatkov/hpc-math-core/tree/main/docs/experiments/sme-mt)):

| Threads | FP32 N = 1024 | 2048 | 4096 | FP64 N = 1024 | 2048 | 4096 |
|--:|--:|--:|--:|--:|--:|--:|
| 1 | 1,536 | 1,553 | 1,592 | 423 | 399 | 414 |
| 2 | 1,690 | 1,868 | 2,921 | 466 | 720 | 839 |
| 6 | 1,812 | 2,802 | 3,350 | 647 | 845 | 915 |
| 7 | **2,808** | 2,881 | **3,607** | **791** | 892 | 901 |
| **8** | 2,768 | **3,096** | 3,500 | 767 | 885 | 920 |
| 12 | 2,606 | 3,053 | 3,551 | 779 | 876 | 926 |
| Accelerate, all cores | 3,253 | 3,263 | 3,149 | 825 | 792 | 790 |

- **Short calls stay on one cluster.** At N = 1024 a call lasts about a
  millisecond, and two threads run barely faster than one (1,690 against
  1,536): both stay on one cluster. At N = 4096 a call lasts tens of
  milliseconds, the scheduler has time to move one of them, and two threads
  reach 1.8×.
- **More than six threads improve use of both units.** The jump from six
  to seven threads at N = 1024 (1.8 → 2.8 TFLOP/s) is consistent with work
  spreading beyond one six-core cluster. Placement remains the scheduler's
  decision. Eight threads are best, or within 3% of best, at every measured
  size, so that is the default. Twelve provide no further benefit.
- **Dynamic chunks make the extra threads harmless.** With an equal band of
  rows per thread, the unit hosting more threads would finish last. With
  chunks taken from a counter, a unit with more threads simply takes more
  chunks.
- **The price is cores.** Eight P-cores are tied up to keep two units busy,
  most of them waiting their turn on a shared unit. The threads are also
  created on every call, which, together with placement, holds N = 1024 at
  87% of Accelerate. Below N ≈ 512 the single-threaded `gemm_sme` is faster
  (250 against 16 GFLOP/s at N = 64).

From N = 2048 up, `gemm_sme_mt` matches or beats Accelerate on all cores.
At N = 4096 it reaches 3.49 TFLOP/s FP32 (110% of Accelerate, 89% of the
two units' 3.93 TFLOP/s) and 910 GFLOP/s FP64 (115%, 91% of
1.00 TFLOP/s), with Accelerate measured in the same run ([where it
stands](#where-it-stands)). A persistent thread pool, which would remove
the per-call thread start-up, hasn't been tried.

## Engineering details that decide the result

- **Declare ZA usage on every helper.** Every helper the k loop calls is
  declared `__arm_streaming __arm_inout("za")`, like
  [`outer_step`](https://github.com/vdeviatkov/hpc-math-core/blob/c0e9ac67e53a21632f342b3bcdb2dd319901c296/src/gemm/sme.hpp#L618-L626). A streaming helper function without
  `__arm_inout("za")` or `__arm_preserves("za")` is "private-ZA": Clang
  won't inline it into the kernel, and it wraps every call in a lazy save
  of the ZA state. Inside the k loop, that takes the kernel from about
  1,290 to 270 GFLOP/s (not part of the recorded data).
- **Compile for the CPU, not the architecture.** `-march=armv9-a+sme2`
  compiles, but the binary fails with `SIGILL`: Clang sizes the ZA save area
  with a non-streaming SVE instruction, which Apple's cores don't
  implement. `-mcpu=apple-m4` avoids it. Since only running the binary
  reveals the problem, the build compiles and runs a small SME program to
  choose the flags ([`CMakeLists.txt`](https://github.com/vdeviatkov/hpc-math-core/blob/c0e9ac67e53a21632f342b3bcdb2dd319901c296/CMakeLists.txt#L40-L115)).
- **Pad edges in the packing, not in the kernel.** Packing
  ([`pack_a`](https://github.com/vdeviatkov/hpc-math-core/blob/c0e9ac67e53a21632f342b3bcdb2dd319901c296/src/gemm/sme.hpp#L482-L504), [`pack_b`](https://github.com/vdeviatkov/hpc-math-core/blob/c0e9ac67e53a21632f342b3bcdb2dd319901c296/src/gemm/sme.hpp#L544-L567)) fills
  partial strips with zeros, so every FMOPA runs on full vectors with an all-true
  predicate. Only the loads and stores of C into ZA are predicated at the
  matrix edges.

## Correctness

The [test suite](https://github.com/vdeviatkov/hpc-math-core/blob/main/tests/test_gemm.cpp)
compares all SME variants with `gemm_naive`, which is separately checked
against hand-computed products. Inputs use fixed seeds and finite values
in [−1, 1]. C is pre-filled with 123 to catch accidental accumulation
instead of overwriting.

An element passes if `|C − C_ref| ≤ tol · (1 + |C_ref|)`, with tol = 1e-4
for FP32 and 1e-10 for FP64. The 32 base shapes include empty matrices,
rectangles and sizes around vector and tile boundaries. Larger edge cases
cross every cache block: K = 4113, M = 1031 and N = 4103 exercise partial
blocks and reloading partial sums into ZA.

Packing A is checked as a bit-preserving copy, including NaN payloads,
denormals and negative zero. In-place B is tested with padded leading
dimensions and K spanning multiple blocks. Large benchmark sizes are not
checked element by element in this suite; smaller cases cover their full
and partial block paths, and the phase-timing experiment checks each
layout against the packed driver before timing.

Tests and benchmarks use `-O3 -ffast-math`. SME intrinsics accumulate in
k order, while the compiler may reorder the C++ reference arithmetic,
hence the tolerance. GEMM tests use finite inputs; NaN and infinity
propagation is neither tested nor guaranteed.

## Where it stands

GFLOP/s by matrix size. `gemm_sme` is single-threaded, so the fair
comparison is with Accelerate limited to one thread
(`VECLIB_MAXIMUM_THREADS=1`); Accelerate's default, multi-threaded figures
are listed separately. Peak is 1,963 GFLOP/s FP32 and 500 FP64 for one SME
unit, twice that for two. Each table is one run
([single thread](https://github.com/vdeviatkov/hpc-math-core/blob/main/docs/experiments/sme2-gemm/head_to_head.json),
[all cores](https://github.com/vdeviatkov/hpc-math-core/blob/main/docs/experiments/sme-mt/default.json)).
The libraries are called through thin wrappers:
[`gemm_kleidiai`](https://github.com/vdeviatkov/hpc-math-core/blob/main/src/gemm/kleidiai.hpp) and, for Accelerate's
`cblas_sgemm` / `cblas_dgemm`, [`gemm_amx`](https://github.com/vdeviatkov/hpc-math-core/blob/main/src/gemm/amx.hpp).

| One thread | N = 256 | 512 | 1024 | 2048 | 4096 | % of one unit's peak at N = 4096 |
|---|--:|--:|--:|--:|--:|--:|
| NEON, blocked, register-tiled, FP32 ([part 1](simd-gemm.md)) ¹ | 123 | **124** | 121 | — | 102 | 71% of NEON's ~144 |
| `gemm_sme`, FP32 | 770 | 1,323 | 1,556 | 1,546 | **1,600** | 82% |
| Arm KleidiAI, FP32 | 1,072 | 1,509 | **1,694** | 1,560 | 1,099 | 56% |
| Apple Accelerate, FP32, single thread | **1,707** | 1,697 | 1,653 | 1,704 | 1,599 | 81% |
| `gemm_sme`, FP64 | 320 | 407 | **433** | 422 | 431 | 86% |
| Apple Accelerate, FP64, single thread | **461** | 423 | 366 | 394 | 394 | 79% |

| All cores (Accelerate's default) | N = 256 | 512 | 1024 | 2048 | 4096 | % of two units' peak at N = 4096 |
|---|--:|--:|--:|--:|--:|--:|
| Apple Accelerate, FP32, all cores | 1,717 | 2,581 | 3,207 | **3,231** | 3,162 | 81% |
| Apple Accelerate, FP64, all cores | 463 | 784 | **830** | 788 | 794 | 79% |
| `gemm_sme_mt`, FP32, 8 threads ² | 392 | 1,659 | 2,781 | 3,116 | **3,487** | 89% |
| `gemm_sme_mt`, FP64, 8 threads ² | 291 | 626 | 761 | 896 | **910** | 91% |

¹ Part 1's kernel with its 6 × 4 tile and default cache block. NEON's peak
assumes the 4.49 GHz core clock measured in part 1's register-tile runs;
the SME rows ran at 3.94–3.99 GHz, so the two come from different runs and
clocks. Part 1's [packed-B kernel](simd-gemm.md#step-5-pack-b)
(`gemm_simd_packed<Q>`) removes NEON's drop at N = 4096: 120 GFLOP/s
there, 123 at N = 1024, from a separate run.

² Median of 5 interleaved repetitions, in the same run as the Accelerate
rows: 110% (FP32) and 115% (FP64) of Accelerate at N = 4096. Step 5's
thread sweep is a separate run.

- SME is **13× the best NEON result** on the same core (1,600 GFLOP/s at
  N = 4096 against 124 at N = 512; at N = 4096 alone, 16×), from different
  runs and clocks.
- On one thread, `gemm_sme` reaches 91–100% of Accelerate for N ≥ 1024 in
  FP32. In FP64 it's within 4% at N = 512 and ahead from N = 1024.
  Accelerate's lead is largest at small N, where `gemm_sme`'s fixed costs
  (allocating and packing buffers, entering streaming mode) aren't spread
  over enough work.
- KleidiAI uses a 2 × 2-tile micro-kernel written in assembly by Arm, and
  packs both operands. It's a micro-kernel library and leaves cache
  blocking to the caller. Called once on the whole matrix, as here, it
  leads at N ≤ 1024 and falls to 1,099 GFLOP/s at N = 4096.
- With all cores, Accelerate roughly doubles its one-thread throughput from
  N = 1024 up (FP32 1.9–2.0×; FP64 2.0–2.3×, the 2.3× at N = 1024 where
  its one-thread FP64 dips to 366), as two SME units would predict.

## Limitations

- **One machine.** One M4 Max system, with the P-core clock at
  3.94–3.99 GHz in these runs; the comparison tables are one run each.
- **The peak is measured, not published.** Apple documents no figures for
  its matrix unit. The 1.96 TFLOP/s per unit comes from the `FMOPA`
  throughput loop, and every percentage of peak here rests on it.
- **Square matrices only.** The cache blocks were swept on square sizes;
  strongly non-square shapes may have optima elsewhere.
- **No counters, no pinning.** macOS exposes neither hardware counters nor
  thread-to-cluster pinning, so cache behaviour is inferred from throughput
  and latency, and `gemm_sme_mt`'s thread placement from its speed.
- **Libraries as black boxes.** Accelerate's internals aren't visible, and
  KleidiAI is called on the whole matrix without the cache blocking its
  design leaves to the caller. Its N = 4096 figure measures that use, not
  the micro-kernel's limit.

## Takeaways

1. **Measure the instruction first.** FMOPA's latency is four times its
   issue interval, which sets the minimum number of independent
   accumulators. The single-tile kernel landing at 96% of the single-chain
   ceiling confirms the diagnosis.
2. **Count bytes per flop, then measure the shape.** Peak needs about
   315 GB/s of operands, so how each loaded vector is reused matters. But
   the balanced 2 × 2, which loads the fewest vectors, is up to 7% slower
   than the 1 × 4 the measurements chose: the difference is in moving data
   around the loop, not in the loop itself.
3. **Block for the cache the unit actually uses, and decide what stays
   there.** The SME unit is fed from the cluster's L2, so GotoBLAS's blocks
   are sized for L2, not L1. Keeping an 8 MiB A block resident and
   streaming B through it beats keeping a 16 MiB B panel resident by up to
   11% at N = 4096. The resident block should fill about half the cache,
   not all of it.
4. **Pack both operands.** A has to be transposed for the hardware, and B
   is packed so that performance doesn't depend on the caller's layout.
   Together the copies cost 7–10% and remove a 3× cliff.
5. **Count the units, then make sure the threads reach them.** Two SME
   units need two threads in principle, but without pinning the scheduler
   decides placement. On this M4 Max, eight threads use both units more
   reliably, and a shared work counter balances their work.

**Next:** [part 3](sme2-cache-associativity.md) takes that cliff apart: why
a 16 KiB row stride cuts the throughput to a third, which cache the
conflicts are in, and what padding and packing each cost.

## Reproduce

```bash
git clone https://github.com/vdeviatkov/hpc-math-core && cd hpc-math-core
cmake -B build -DCMAKE_BUILD_TYPE=Release -DHPC_ENABLE_SME=ON   # Apple M4 or later
cmake --build build --parallel
ctest --test-dir build

./build/benchmarks/bench_gemm --benchmark_filter='Sme|KleidiAI'   # the kernels
VECLIB_MAXIMUM_THREADS=1 ./build/benchmarks/bench_gemm --benchmark_filter=Amx
./build/benchmarks/bench_gemm --benchmark_filter='^SmeMtT'          # thread-count sweep (wall clock)
./build/benchmarks/sme_fmopa                                       # FMOPA latency and throughput
./build/benchmarks/cache_chase sizes                               # cache latencies
./build/benchmarks/cache_chase tlb                                 # TLB sizes
```

The kernels are in
[`src/gemm/sme.hpp`](https://github.com/vdeviatkov/hpc-math-core/blob/main/src/gemm/sme.hpp):
the four steps and `gemm_sme_mt`, as templates over the element type, the
ZA tile shape and the cache blocks. Raw data for every table here is in
[experiments/sme2-gemm](https://github.com/vdeviatkov/hpc-math-core/tree/main/docs/experiments/sme2-gemm)
and [experiments/sme2-machine](https://github.com/vdeviatkov/hpc-math-core/tree/main/docs/experiments/sme2-machine),
and the full benchmark tables are in
[docs/benchmarks.md](https://github.com/vdeviatkov/hpc-math-core/blob/main/docs/benchmarks.md).
Benchmarks are medians of repeated runs on a desktop machine under moderate
load; each experiment's folder records its conditions.
