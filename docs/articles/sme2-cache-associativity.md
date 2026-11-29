---
title: "A Power-of-Two Stride Cuts SME2 GEMM Throughput by Two Thirds on Apple M4"
description: "Why a power-of-two row stride cuts Apple M4 SME2 throughput by two thirds, how padding and packing fix it, and how AMD Zen 5 compares."
date: 2026-10-12
series_part: 3
permalink: /articles/sme2-cache-associativity.html
---
# A power-of-two stride cuts SME2 GEMM throughput by two thirds on Apple M4

*Apple M4 Max, one thread, FP32, with one AMD Zen 5 core for comparison.
How the kernel is built, and the machine's caches, TLBs and SME unit, are
covered in [part 2](sme2-gemm.md).*

> **Matrix multiplication, from SIMD to Tensor Cores** · 1. [SIMD on CPU cores](simd-gemm.md) · 2. [The SME2 matrix unit](sme2-gemm.md) · **3. Cache-set conflicts** (this article) · 4. [CUDA on an RTX 5080](cuda-gemm.md) · 5. [Low-precision formats](lowp-gemm.md)

A matrix multiplication written for ARM's Scalable Matrix Extension (SME2)
reached **1,494 GFLOP/s at N = 4000 but only 480 GFLOP/s at N = 4096**.
The larger problem does 7% more work, and its throughput drops by 68%. This
article tracks down why and measures both fixes.

**Key results**

- The slowdown follows the **byte distance between B's rows**, not the
  matrix size: padding each row of B by 128 bytes at N = 4096 makes the
  kernel **3.1× faster** with the same arithmetic.
- At a 16 KiB stride, the rows the kernel reuses compete for a few cache
  sets. Where the kernel collapses points to **L2 set conflicts**, not L1.
- **Packing B** removes the cliff at any stride, for 3–5.5% of the
  runtime.
- **On AMD Zen 5 the same mechanism costs 14–17%**, not 68%. Counted with
  `perf`, the conflicts are in L1 and L2, and the evicted lines return
  from an L3 only 45 cycles away.

## The kernel and the B operand

The kernel computes `C = A × B` for row-major matrices. SME's `FMOPA`
instruction adds the outer product of two vectors into ZA, a 2-D
accumulator. With the M4's 512-bit streaming vector length (16 FP32
lanes), ZA holds four 16 × 16 FP32 tiles. The experiments here arrange them
2 × 2, a 32 × 32 block of C. (The library's measured arrangement is 1 × 4,
whose 64-column B strips have 256-byte rows. Its in-place kernel shows the
same cliff: 516 against 1,616 GFLOP/s packed at N = 4096,
[part 2](sme2-gemm.md#packing-b-control-over-the-stride).)

```text
for k in 0 .. Kc-1:
    a = A[i .. i+31, k]                  // column segment of A: 2 vectors
    b = B[k, j .. j+31]                  // row segment of B: 2 vectors, one svld1_x2
    C[i .. i+31, j .. j+31] += a ⊗ b     // 4 FMOPAs, one per ZA tile
```

A's 32 values are a row apart each, and streaming mode has no gather load,
so A is always packed into strips where each column segment is contiguous.
B's 32 values are already next to each other, so B can be read **in
place**, with row `k` of the segment at `B + k·ldb + j`. Or B can be
**packed**: each 32-column strip of a `Kc`-row block is copied into a
contiguous buffer, 128 bytes per row
([`pack_b`](https://github.com/vdeviatkov/hpc-math-core/blob/c0e9ac67e53a21632f342b3bcdb2dd319901c296/src/gemm/sme.hpp#L544-L567)).

Both variants run the same driver,
[`sme_detail::blocked_driver<float, PackB>`](https://github.com/vdeviatkov/hpc-math-core/blob/c0e9ac67e53a21632f342b3bcdb2dd319901c296/src/gemm/sme.hpp#L746-L830),
with GotoBLAS cache blocking `Mc = 1024`, `Kc = 2048`, `Nc = 4096`. Only
where B comes from differs:

| | B in place | B packed |
|---|---|---|
| A packing, blocking, ZA tiles, FMOPAs | identical | identical |
| Row k of a B strip | `B + k·ldb + j` | `strip + k·128 B` |
| Cost of copying B | none | included in every timing |

What matters is the **B strip**: 2,048 rows × 32 floats = 256 KiB. The
macro-kernel runs one strip against the 32 A strips of an Mc block, one
after another, so the strip has to stay cached across those 32 passes.
Packed, the strip is 256 KiB of contiguous memory. In place at
`ldb = 4096`, it's 2,048 pieces of 128 bytes, 16 KiB apart, spread over
32 MiB of address space.

## N = 4096 runs at a third of the speed of N = 4000

Square matrices around 2048 and 4096, so the row stride is `N × 4` bytes.
Median of 3 interleaved repetitions; each timed call includes scratch
allocation and all packing. (This is a separate run from part 2's step
tables; the same kernels agree between the two within 2–3%.)

![Throughput near N = 2048 and 4096, B in place and packed](assets/sme2-size-sweep.svg)

| N | B row stride | B in place, GFLOP/s | B packed, GFLOP/s |
|---:|---:|---:|---:|
| 1984 | 7,936 B | 1,570 | 1,561 |
| 2016 | 8,064 B | 1,572 | 1,555 |
| **2048** | **8,192 B** | **636** | 1,485 |
| 2080 | 8,320 B | 1,462 | 1,440 |
| 4000 | 16,000 B | 1,494 | 1,515 |
| 4032 | 16,128 B | 1,489 | 1,529 |
| 4064 | 16,256 B | 1,476 | 1,525 |
| **4096** | **16,384 B** | **480** | 1,506 |
| 4128 | 16,512 B | 1,356 | 1,433 |

The dips sit exactly on the powers of two: −60% at 2048 and −68% at 4096
against the size just below, mostly recovered 32 columns either side.
Packed B shows no cliff at all.

## Same multiplication, different stride: the cliff follows the bytes

Changing N also changes the work and the memory footprint. A cleaner test
fixes `M = N = K = 4096` and stores B in a wider buffer, so only the row
stride `ldb` changes. The padding columns are never read
([`time_bstride`](https://github.com/vdeviatkov/hpc-math-core/blob/c0e9ac67e53a21632f342b3bcdb2dd319901c296/benchmarks/bench_gemm.cpp#L356-L369) in `bench_gemm.cpp`).

![Same 4096 × 4096 multiplication with four leading dimensions of B](assets/sme2-padding.svg)

| ldb | B row stride | B in place, GFLOP/s | B packed, GFLOP/s |
|---:|---:|---:|---:|
| **4096** | **16,384 B** | **480** | 1,506 |
| 4097 | 16,388 B | 1,283 | 1,527 |
| 4128 | 16,512 B | 1,465 | 1,553 |
| 4160 | 16,640 B | 1,498 | 1,532 |

One extra cache line per row (`ldb = 4128`) makes B 0.5 MiB larger and the
in-place kernel **3.1× faster**. The arithmetic and the useful data don't
change; the allocation and page footprint grow by about 0.8%.
`ldb = 4097` recovers less, because its 128-byte row segments no longer
start on a cache-line boundary, so each one spans two lines.

## Why 16 KiB is special: rows competing for one cache set

A set-associative cache stores each line in one set, chosen from the
line's address, and each set holds a fixed number of lines (its ways). In
the simplest scheme, modulo indexing, the set comes straight from the
address bits just above the line offset.

The two machines' data caches:

**Apple M4 Max, performance core.** Sizes and line size from `sysctl`
(`hw.perflevel0.*`, `hw.cachelinesize`); Apple documents nothing else.

| Level | Size, shared by | Line | Ways | Sets | Latency, cycles | How the set is chosen | Lines a 16 KiB stride keeps |
|---|---|--:|--:|--:|--:|---|--:|
| L1 data | 128 KiB, one core | 128 B | 8 (measured) | 128 (derived) | 3 | Address bits 7–13, modulo (inferred: 128 sets × 128 B is one 16 KiB page, so the index fits in the page offset) | 8 |
| L2 | 16 MiB, 6 cores (one cluster) | 128 B | undocumented | undocumented | 26–27 | Physical address; function undocumented | ~600–700 (measured; modulo indexing would allow 1,024) |
| SLC | ~48 MB, whole chip (unofficial estimate) | undocumented | undocumented | undocumented | ~151 | Memory-side, in front of DRAM; undocumented | not measured |

**AMD Ryzen 9 9950X (Zen 5), one core.** Size, line, ways and sets as Linux
reports them (`/sys/devices/system/cpu/cpu2/cache`).

| Level | Size, shared by | Line | Ways | Sets | Latency, cycles | How the set is chosen | Lines a 4 KiB stride keeps |
|---|---|--:|--:|--:|--:|---|--:|
| L1 data | 48 KiB, one core | 64 B | 12 | 64 | 4 | Address bits 6–11, modulo (inside the 4 KiB page offset) | 12 (measured, = modulo) |
| L2 | 1 MiB, one core | 64 B | 16 | 1,024 | 14 | Physical address bits 6–15, modulo (consistent with measurement) | 256 (measured, = modulo) |
| L3 | 32 MiB, 8 cores (one CCD) | 64 B | 16 | 32,768 | ~45 | Physical address hashed across slices; function undocumented | ≥ 16,384 (measured; modulo would allow 8,192) |

Latency is load-to-use, from a dependent pointer chase in random order over
a contiguous working set that fits the level, at 3.94–3.99 GHz on the M4 and
5.71 GHz on Zen 5. DRAM is 377–437 cycles on the M4 and about 200 on Zen 5
([M4 data](../experiments/sme2-machine/README.md#load-latency-by-working-set),
[Zen 5 data](../experiments/zen5-b-stride/README.md#reading-the-chase)).
"Measured" ways and line counts come from the strided pointer chases below
and in the [Zen 5 section](#the-caches-and-what-a-stride-leaves-of-them). The index
bits for the two L1s and Zen 5's L2 are the simplest mapping that matches
those counts, not a vendor specification.

With the M4 L1's 128-byte lines and 128 sets, modulo indexing makes a
line's set its line number modulo 128. In such a cache, the rows of one B
strip land like this:

```text
B in place, rows 16 KiB apart          B packed, rows 128 B apart
(16,384 B = 128 lines per row)         (one line per row)

  row 0     ──►  set 0                   row 0     ──►  set 0
  row 1     ──►  set 0                   row 1     ──►  set 1
  row 2     ──►  set 0                   row 2     ──►  set 2
  row 3     ──►  set 0                   row 3     ──►  set 3
   …                                      …
  row 2047  ──►  set 0                   row 2047  ──►  set 127

  2,048 rows share one set's ways        16 rows per set, every set used
```

Each in-place row starts exactly 128 lines after the previous one, so all
of them compete for the few ways of a single set, and the rest of the
cache can't help this strip. Packed rows walk through the sets one by one.
Padding B by one line per row (16,512 B, 129 lines) also spreads the rows,
moving each one a set further along.

The model above has the 128 sets of the 128 KiB L1. In the 16 MiB L2, the
same stride would leave about 1/128 of the cache to these rows: roughly a
thousand lines rather than 8. The measurements below find about 600–700.

In general, rows `s` bytes apart (with `s` a multiple of the 128-byte line)
step through the sets `s / 128` at a time, and so use only
`S / gcd(s / 128, S)` of a cache's `S` sets. For a modulo-indexed cache
with 128 sets:

| Row stride | Stride in lines | Sets the strip's rows use |
|---:|---:|---:|
| 16,384 B | 128 | 1 |
| 8,192 B | 64 | 2 |
| 16,000 B | 125 | all 128 |
| 16,512 B | 129 | all 128 |
| 128 B (packed) | 1 | all 128 |

At a power-of-two stride, every row of the strip lands in the same few
sets. Once the strip has more rows than those sets have ways, it evicts its
own rows before the next A strip comes back for them. These are **conflict
misses**, in a cache that has plenty of total capacity. One line more of
stride spreads the rows over every set, which matches the padding
experiment. An 8 KiB stride gives the rows twice as many sets as 16 KiB,
but a 2,048-row strip overflows those too, which fits N = 2048 losing
almost as much as N = 4096.

This is a model of the mechanism, not a map of the M4's cache. Modern
processors can hash higher address bits into the set index ([how each level
picks its set](#how-an-address-picks-its-set-l1-l2-and-llc-slices)), and
Apple doesn't document how the M4's L2 does it. The evidence for conflicts
on this machine comes from controlled experiments: the padding test above
and the capacity measurements below.

## Locating the conflicts: L2, not L1

**The large slowdown appears when a B strip grows to roughly 600 rows.
L1 already loses reuse after eight lines at this stride.** The question
is therefore which cache keeps the rows available after they leave L1,
and why that reuse fails at a few hundred rows.

Each row segment of B in this experiment occupies one 128-byte cache
line. The kernel reads the strip repeatedly, once for each A strip. If
the B lines remain cached between passes, those passes are fast. If they
evict one another, the kernel must fetch them from a slower level on
every pass.

### 1. Find where the GEMM loses reuse

Varying `Kc` changes the number of rows in the B strip. Compare two
layouts: rows 16,384 bytes apart, which conflict, and rows 16,512 bytes
apart, which spread across cache sets. Both perform the same arithmetic.
Only the macro-kernel is timed; A is packed and B laid out beforehand
([`sme_b_stride_probe`](https://github.com/vdeviatkov/hpc-math-core/blob/main/benchmarks/experiments/sme_b_stride_probe.cpp);
N = 1024, Mc = 1024, nine shuffled repetitions).

![Macro-kernel throughput against rows per B strip, rows 16 KiB vs 16,512 B apart](assets/sme2-strip-height.svg)

| Rows per strip (`Kc`) | 16,384-byte stride, GFLOP/s | 16,512-byte stride, GFLOP/s | Conflicting / padded |
|---:|---:|---:|---:|
| 64 | 630 | 786 | 0.80 |
| 256 | 1,200 | 1,434 | 0.84 |
| 512 | 1,267 | 1,652 | 0.77 |
| 576 | 1,236 | 1,677 | 0.74 |
| **640** | **946** | 1,668 | **0.57** |
| 1024 | 626 | 1,698 | 0.37 |
| 2048 | 500 | 1,584 | 0.32 |

The important comparison is **576 → 640 rows**. With the conflicting
stride, throughput falls from 1,236 to 946 GFLOP/s; with padding, it stays
near 1,670. As the strip grows further, only the conflicting layout keeps
slowing down. This suggests that the conflicting layout has exhausted a
cache's usable capacity, even though the padded layout still fits.

But throughput alone does not identify that cache. For that, measure
load latency separately.

### 2. Identify the cache from load latency

A pointer chase repeatedly visits one line per row. Each load depends on
the previous load's result, so the CPU cannot hide the latency by issuing
the loads together. Increasing the number of lines reveals when they stop
fitting in each cache. The chase runs at two strides: 16 KiB, which
conflicts, and 16,512 bytes, which spreads the lines over all the sets.
Both put every line on its own 16 KiB page, so they miss the TLB equally;
only the set mapping differs
([`cache_chase`](https://github.com/vdeviatkov/hpc-math-core/blob/main/benchmarks/experiments/cache_chase.cpp)).

This runs on the CPU core without SME (cycles per load at 4.41 GHz;
best of five repetitions, in a separate run):

| Lines | 8 | 16 | 256 | 512 | 640 | 768 | 1,024 | 2,048 |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| 16,384 B apart | 3 | 22 | 32 | 35 | 36 | 50 | 100 | 152 |
| 16,512 B apart | 3 | 3 | 9 | 11 | 11 | 12 | 12 | 30 |

There are three useful observations:

- **L1 reuse ends after eight lines at 16 KiB.** Eight lines take three
  cycles per load; 16 take 22 cycles, consistent with L2 access. L1
  conflicts are therefore already present far below the GEMM's roughly
  600-row drop.
- **L2 reuse ends at roughly 600–700 lines.** At 16 KiB, latency stays
  flat at about 33–36 cycles up to ~576 lines, then rises from 640–768
  (the exact point varied across four runs) toward the much higher
  latencies beyond L2. The plateau sits above the
  22 cycles of the 16-line chase because every line is on its own page, and the
  first-level TLB holds only 128 entries.
- **The padded stride removes both steps.** With the same number of
  pages, lines 16,512 bytes apart stay in L1 (9–12 cycles, the extra over
  three cycles being the TLB) up to 1,024 lines, which is all of the
  128 KiB L1. They reach L2 only beyond that capacity. So the losses at
  16 KiB come from the sets the stride can use, not from the TLB.

### 3. Connect the two experiments

The GEMM loses substantial reuse between 576 and 640 rows. The CPU
pointer chase falls out of L2 between about 640 and 768 lines at the same
stride, and not at all with padding. The thresholds are close but need
not be identical: the two tests have different access patterns, and the
GEMM also keeps A and C in the cache.

Together, the results point to **L2 conflicts as the cause of the large
collapse**. L1 conflicts may contribute to the smaller penalty already
visible at short strips, but they do not explain the new drop near 600
rows. At 640 rows the useful B data is only 80 KiB, far below the 16 MiB
L2's total capacity; the problem is how few sets this stride can use.

This remains an inference. Neither experiment reveals the M4's set
mapping or directly counts SME cache misses. The evidence is the
combination of a stride-dependent throughput drop, recovery with padding,
and a latency test in which the same padding, with the same number of
pages, keeps the lines out of L2.

## Fix 1: pad the leading dimension

Padding B's rows by one cache line removes the cliff: 480 → 1,465 GFLOP/s
at N = 4096. It costs 0.8% more memory and no code. It isn't a complete
fix, for two reasons:

- The caller owns B's layout. A library that receives a matrix with a
  16 KiB stride can't pad it without copying it, and a copy is what packing
  is.
- Even padded, B in place trails packed B by 4–8% (6–8% from N = 3072
  up). Macro-kernel only, `ldb = N + 32`:

| N | 1024 | 2048 | 3072 | 3584 | 4096 | 4224 |
|---|--:|--:|--:|--:|--:|--:|
| in place / packed | 0.96 | 0.95 | 0.92 | 0.92 | 0.92 | 0.92 |

## Fix 2: pack B, and why it wins

Packing copies each strip once per `Kc` block, and every reuse then reads a
contiguous 128-byte stream, whatever the caller's stride. The cost can be
measured directly, with a clock around each phase of the same driver
([`sme_b_layout`](https://github.com/vdeviatkov/hpc-math-core/blob/main/benchmarks/experiments/sme_b_layout.cpp);
N = 4096, 15 shuffled repetitions, medians in milliseconds):

| ldb | B | End to end | Pack A | Pack B | Compute |
|---:|:--|--:|--:|--:|--:|
| 4096 | in place | 281.2 | 3.75 | — | 278.9 |
| 4096 | packed | 91.1 | 3.84 | 4.94 | 82.4 |
| 4128 | in place | 92.9 | 3.74 | — | 89.0 |
| 4128 | packed | 88.5 | 3.76 | 2.54 | 82.0 |
| 4160 | in place | 93.2 | 3.77 | — | 89.6 |
| 4160 | packed | 88.4 | 3.81 | 2.49 | 81.7 |

- At the 16 KiB stride, packing costs 4.9 ms and saves 196 ms of compute.
- With an already padded stride, packing costs 2.5 ms and still saves
  7–8 ms. Packed B was faster end to end in all 15 repetitions.
- With packed B, compute takes the same 82 ms for every `ldb`, because the
  macro-kernel only ever sees the packed layout.

The copy is cheap because each element of B is copied once, while the
compute reads it once per A strip: 32 times per A block, `M / 32` times in
all. At these sizes it pays for itself several times over.

## The same experiment on AMD Zen 5

Part 1's AVX-512 kernel, `gemm_simd_blocked<Zmm>`, also reads B in place,
and it also slows down at power-of-two sizes: FP32 at N = 1024 and FP64 at
N = 512, both with rows 4 KiB apart ([part 1](simd-gemm.md)). Here the
experiments above are repeated on one core of an AMD Ryzen 9 9950X, with a
GEMM built from the library's micro-kernel at an 8 × 2 register tile and
64-row blocks
([`avx512_b_stride`](https://github.com/vdeviatkov/hpc-math-core/blob/main/benchmarks/experiments/avx512_b_stride.cpp),
data in [experiments/zen5-b-stride](https://github.com/vdeviatkov/hpc-math-core/tree/main/docs/experiments/zen5-b-stride)).
The library kernel itself, with an 8 × 3 tile and 512 × 256 × 512 blocks,
drops 5% from FP32 N = 512 to 1024 in `bench_gemm`
([docs/kernels](https://github.com/vdeviatkov/hpc-math-core/blob/main/docs/kernels/README.md)).
The core runs at 5.71 GHz, pinned, on an idle machine, with GCC 13.3.

### The caches, and what a stride leaves of them

Zen 5's cache geometry is in the [table above](#why-16-kib-is-special-rows-competing-for-one-cache-set):
64-byte lines, L1 with 64 sets of 12 ways, L2 with 1,024 sets of 16 ways.
In a modulo-indexed cache, lines `s`
bytes apart use `sets / gcd(s / 64, sets)` of its sets. For L1, every
multiple of 4 KiB (64 lines) gives the same result: one set, 12 lines. L2
aliases every 64 KiB, so its share halves each time the stride doubles.

The pointer chase measures this directly. Unlike the M4's, it runs on
2 MiB huge pages, so a strided walk doesn't also miss the TLB. Cycles per
load at 5.71 GHz:

| Lines | 12 | 16 | 64 | 96 | 128 | 192 | 256 | 384 | 16,384 | 32,768 |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| 64 B apart (dense) | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 14 | 43 |
| 4 KiB apart | 4 | **14** | 14 | 14 | 14 | 14 | 14 | **45** | 45 | 197 |
| 8 KiB apart | 4 | **14** | 14 | 14 | 14 | **45** | 45 | 45 | 45 | 275 |
| 16 KiB apart | 4 | **14** | 14 | **45** | 46 | 35 | 46 | 46 | 47 | 174 |
| 4 KiB + 64 B apart | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 37 | 48 |

At every power-of-two stride, L1 (4 cycles) keeps exactly 12 lines, and
L2 (14 cycles) keeps 256, 128 and 64 lines at 4, 8 and 16 KiB (16 at
64 KiB). Those are the modulo model's numbers, to the line. One line more
of stride keeps everything in L1 up to its 768-line capacity. L3 (about
45 cycles) keeps 16,384 lines even at these strides, at least twice what
plain modulo indexing of its 32,768 sets would allow, so its set index
isn't just the plain address bits. (The 192-line value at 16 KiB, 35, sits
between two levels and is a single sample.)

### What it costs the GEMM

The same multiplication with only B's row stride changed, as on the M4,
using fixed 64 × 256 × 512 blocking and the 8 × 2 micro-kernel. This
harness isn't `bench_gemm`, and its absolute numbers are about a fifth
lower (220 against 282 GFLOP/s at N = 1024), so only the ratios matter:

| N = M = K | B rows `4N` bytes apart | + 64 B | Change |
|---|--:|--:|--:|
| 1024 (4 KiB) | 220 | 255 | −14% |
| 2048 (8 KiB) | 209 | 250 | −16% |
| 4096 (16 KiB) | 178 | 214 | −17% |

GFLOP/s, median of 5. Changing N instead shows the same dips against the
mean of the neighbouring sizes: −13% at N = 1024 (992: 258, 1024: 222,
1056: 253), −17% at 2048 and −16% at 4096. The M4 lost 68% at N = 4096;
Zen 5 loses about a sixth.

### Which cache: L1 for short strips, L2 from 256 rows

The strip-height sweep changes only how many rows (Kc) the reused block of
B has, at several strides (M = 512, K = 2048, N = 1024, GFLOP/s):

| Rows per block | 4 KiB | 8 KiB | 16 KiB | 6 KiB | 4,352 B | 4 KiB + 64 B | 8 KiB + 64 B | 16 KiB + 64 B |
|---:|--:|--:|--:|--:|--:|--:|--:|--:|
| 16 | 148 | 204 | 204 | 240 | 253 | 251 | 251 | 250 |
| 64 | 251 | 225 | 207 | 296 | 306 | 305 | 305 | 271 |
| 256 | 274 | 240 | 220 | 313 | 313 | 313 | 308 | 259 |
| 384 | 261 | 202 | 217 | 308 | 311 | 307 | 302 | 256 |
| 512 | 246 | 177 | 170 | 243 | 271 | 296 | 280 | 236 |
| 1024 | 167 | 184 | 140 | 215 | 269 | 279 | 279 | 215 |

(One run per cell, [`height.csv`](https://github.com/vdeviatkov/hpc-math-core/blob/main/docs/experiments/zen5-b-stride/height.csv); the CSV also has 32, 48, 96, 128, 192 and 768 rows.)

The same configurations counted with `perf`, per 1,000 FP operations, each
power-of-two stride against the same stride + 64 B
([data](https://github.com/vdeviatkov/hpc-math-core/blob/main/docs/experiments/zen5-counters/height.csv)):

| Rows per block | L1 misses, 4 / 8 / 16 KiB | L2 demand misses, 4 / 8 / 16 KiB |
|---:|---|---|
| 16 | +65% / +79% / +77% | +15% / −54% / −56% |
| 64 | +44% / +67% / +65% | +55% / +38% / +29% |
| 256 | 0% / +11% / +13% | +42% / +27% / +39% |
| 512 | −8% / +2% / +4% | +81% / +88% / +72% |

- **Short strips lose to L1 conflicts.** At 16 rows, a strip's lines
  already outnumber the 12 L1 ways its rows share. L1 misses rise 65–79%
  while L2 misses don't, and the GEMM loses 18–41%.
- **From 256 rows, the loss is L2 conflicts.** L1 misses change by at most
  13%, because a block this large misses L1 at any stride. But L2 demand
  misses rise 27–88%: at 4, 8 or 16 KiB the strip's rows can use only 256,
  128 or 64 of L2's lines, fewer than the strip holds. The library kernel's
  TileK is 256, so it's in this regime. The missed lines come from L3
  (fills from DRAM don't change), which keeps the cost at 12–22% here
  instead of the M4's two thirds.
- **From 512 rows,** the block fills L2 by itself (1 MiB) with nothing left
  for A and C, and it's streamed from L3 at every reuse. Every stride slows
  down. Power-of-two strides lose 17–44% against padded ones, and 6 KiB
  loses 11–20% against 4,352 B.

So on Zen 5 the stride matters whenever B's rows are a multiple of 4 KiB
apart (FP32 with N a multiple of 1024, FP64 with N a multiple of 512), and
it costs this GEMM 14–17%. On the M4 the same mechanism costs two thirds.
Padding by one line removes it.

Packing helps too, but less here than on the M4. In this harness's loop
order, each B block is packed once per 64-row block of A, so packing still
reads the strided B N / 64 times. Packed, the GEMM runs at 238, 231 and
202 GFLOP/s at the three power-of-two strides, and at 269, 269 and 234 when
padded. A GotoBLAS loop order, as in part 2, packs each block of B only
once. [Part 1's Step 5](simd-gemm.md#step-5-pack-b) does that on Zen 5 with
the library's tiles and blocks: at N = 4096, AVX-512 runs at 319 GFLOP/s
packed against 294 in place (+8%), and AVX2, whose 4 KiB strides hurt it
most, at 167 against 104 (+60%).

## How an address picks its set: L1, L2, and LLC slices

The modulo model explains why regular strides can cause conflicts, but
address translation and cache indexing determine the actual mapping.

L1 can look up a set while the TLB translates the address when its index
bits lie within the page offset. On both machines one way of L1 is exactly
one page (64 sets × 64 B = 4 KiB on Zen 5, 128 sets × 128 B = 16 KiB on
the M4), so the index is bits 6–11 and 7–13 respectively
([table](#why-16-kib-is-special-rows-competing-for-one-cache-set)). A
page-sized stride repeats those index bits, and the pointer chases retain
exactly 12 and eight lines, one set's ways, before latency rises to L2.

L2 indexing extends above the page offset. The physical pages assigned by
the OS can therefore affect which sets a virtual stride reaches. The
Zen 5 pointer chase uses 2 MiB huge pages, keeping the relevant physical
and virtual address bits equal; its capacity thresholds match the modulo
model exactly. The M4's physical mapping and index function are unknown.
Page allocation could contribute to its varying conflict threshold, but
these experiments do not isolate that cause.

Last-level caches may distribute addresses across slices and use more
complex indexing. Zen 5's L3 retains more strided lines than a simple
modulo model predicts. That demonstrates the limits of the model; it does
not identify the hash or the slice mapping.

## Where an evicted line goes: L1/L2 inclusion and the LLC

A conflict miss does not necessarily go to DRAM. Its cost depends on which
cache can supply the evicted line.

On Zen 5, the pointer chase measures about four cycles for L1, 14 for L2
and 45 for L3. The GEMM counters show that the extra L2 misses are served
from L3, with no increase in DRAM fills. That nearby fallback helps explain
why the tested strides reduce GEMM throughput by 14–17%.

On the M4, the conflicting capacity points to L2. The measured latency
beyond L2 is much higher: about 150 cycles for a 32 MiB working set, and
380–440 cycles for DRAM. Losing L2 reuse can therefore be more expensive.
This is a plausible explanation for the larger slowdown, rather than a
complete accounting of it: macOS exposes no counters here, and Apple's
L2 and system-cache policies are undocumented.

The practical distinction is the distance to the next usable copy of a
line. A capacity or conflict problem can be relatively cheap when another
nearby cache absorbs the misses, and costly when it cannot.

## Limitations

- **The M4's L2 mapping and replacement policy are unknown.** The set-index
  function, the number of ways and how lines are chosen for eviction are
  undocumented, and nothing here measures them. The cache model above
  explains the mechanism; it doesn't describe the M4's L2.
- **Two machines.** The M4 results come from one M4 Max system, under the
  load conditions recorded with the data, and the Zen 5 results from one
  Ryzen 9 9950X core. Other chips, or other variants of these, may break at
  different thresholds.
- **One kernel configuration.** The thresholds belong to these matrix
  shapes, this micro-kernel and these block sizes. Other shapes and blocks
  may move them.
- **Counted on Zen 5, inferred on the M4.** On Zen 5 the mechanism is
  measured with hardware counters (L1 and L2 misses, above). On the M4, the
  case for L2 conflicts rests on throughput and latency thresholds that
  match across experiments; macOS has no public counter API, so cache
  misses weren't counted there.

## Takeaways

1. **Look at strides in bytes, not dimensions.** A row stride that's a
   large power of two leaves few cache sets for all the rows a loop reuses.
   Which level suffers, and how much, depends on the machine: on the M4 it's
   L2, from 8 KiB on, at a cost of up to two thirds; on Zen 5 it's L1 at
   every multiple of 4 KiB and L2 for longer strips, at a cost of 14–17%
   for a GEMM with part 1's micro-kernel (8 × 2 tile, 64-row blocks). 4096
   FP32 columns and 2048 FP64 columns are both 16 KiB.
2. **Test with a padded leading dimension.** Add one cache line's worth
   of elements to `ldb`: 32 FP32 elements on the M4 or 16 on Zen 5. This
   keeps the arithmetic fixed while changing the row stride.
3. **Pack operands that a loop reuses.** In a blocked GEMM, the B strip is
   reused by every A strip. Copying it into a contiguous buffer costs
   3–5.5% and makes performance independent of the caller's layout.
4. **Measure the conflicting capacity.** Sweeping the number of reused rows
   until the stride starts to hurt tells you which cache level is involved,
   without hardware counters. A threshold that halves when the stride
   doubles points to L2 (or another level that aliases at large strides); a
   loss that's the same at every multiple of 4 KiB points to L1.
5. **Measure where misses are served.** Zen 5's extra L2 misses return
   from a nearby L3. The M4 measurements point to a more distant fallback,
   which helps explain its larger loss
   ([cache fallback costs](#where-an-evicted-line-goes-l1l2-inclusion-and-the-llc)).

**Next:** [part 4](cuda-gemm.md) builds the same multiplication on an NVIDIA
GPU, where the bank structure of shared memory plays the role that cache
sets play here.

## Reproduce

The Zen 5 setup is described in its section and in
[experiments/zen5-b-stride](https://github.com/vdeviatkov/hpc-math-core/tree/main/docs/experiments/zen5-b-stride).

Apple M4 Max (P-cores: 128-byte lines, 128 KiB L1 data per core, 16 MiB L2
per cluster, 16 KiB pages), macOS 26.3.1, Apple Clang 17,
`-O3 -mcpu=apple-m4 -ffast-math -funroll-loops`, one thread. Except for the
pointer chase (best of 5, separate run), all results are medians of
repetitions run in randomly interleaved order on a desktop machine under
moderate load. Interquartile ranges, raw samples, source hashes and
per-experiment details are in the
[experiment data](https://github.com/vdeviatkov/hpc-math-core/tree/main/docs/experiments/sme-b-stride).
Inputs are warm in cache between calls. GFLOP/s is `2·M·N·K` divided by the
time per call.

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release -DHPC_ENABLE_SME=ON
cmake --build build --parallel
ctest --test-dir build                       # includes every B layout used here

# size and padding sweeps
./build/benchmarks/bench_gemm --benchmark_filter=BStride/f32 \
    --benchmark_repetitions=3 --benchmark_enable_random_interleaving=true \
    --benchmark_report_aggregates_only=true
./build/benchmarks/sme_b_stride_probe height   # rows per strip
./build/benchmarks/sme_b_stride_probe width    # padded vs packed by width
./build/benchmarks/sme_b_layout 4096 15 3      # phase timing
./build/benchmarks/cache_chase                 # CPU core pointer chase

# Zen 5 (Linux, AVX-512), pinned to one core
taskset -c 2 ./build/benchmarks/avx512_b_stride chase    # pointer chase, huge pages
taskset -c 2 ./build/benchmarks/avx512_b_stride ldb      # stride at fixed N
taskset -c 2 ./build/benchmarks/avx512_b_stride size     # N sweep
taskset -c 2 ./build/benchmarks/avx512_b_stride height   # rows per block
```

The chart data is in [sme2-bstride.csv](assets/sme2-bstride.csv) and the
experiment CSVs; [render_charts.py](assets/render_charts.py) regenerates the
three figures.
