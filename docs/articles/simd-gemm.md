---
title: "Matrix Multiplication with SIMD on Apple M4 and AMD Zen 5: From 0.4 to 328 GFLOP/s on One Core"
description: "Build a SIMD matrix multiplication for Apple M4 and AMD Zen 5. Measurements explain loop order, cache blocking, register tiles, compiler choices and packing."
date: 2026-10-15
series_part: 1
permalink: /articles/simd-gemm.html
---
# Matrix multiplication with SIMD on Apple M4 and AMD Zen 5: from 0.4 to 328 GFLOP/s on one core

*Measured with one thread on an Apple M4 Max P-core and on one core of an
AMD Ryzen 9 9950X (Zen 5). The code is in
[hpc-math-core](https://github.com/vdeviatkov/hpc-math-core).*

> **Matrix multiplication, from SIMD to Tensor Cores** · **1. SIMD on CPU cores** (this article) · 2. [The SME2 matrix unit](sme2-gemm.md) · 3. [Cache-set conflicts](sme2-cache-associativity.md) · 4. [GPUs: CUDA and Metal](gpu-gemm.md) · 5. [Low-precision formats](lowp-gemm.md)

A fast matrix multiplication starts with three decisions: loop order,
cache reuse, and the number of independent sums kept in registers. This
article develops those decisions from a textbook triple loop, measuring
each step on Apple M4 and AMD Zen 5. The final SIMD kernel reaches 91% of
a Zen 5 core's measured FP32 peak using fused multiply-add (FMA)
instructions.

**Key results**

- The textbook i-j-k loop runs at **0.4–0.6 GFLOP/s** at N = 4096: it
  touches a new cache line of B for every multiply-add. Reordering it to
  i-k-j is **52–73× faster** in FP32, with no other change.
- The peak is set by the FMA units, **362 GFLOP/s FP32 on a Zen 5 core**
  and ~130 on an M4 P-core, and reaching it takes enough independent
  accumulators to cover the FMA latency: 8–12 on Zen 5, 12–16 on the M4.
- An AVX-512 tile with 8 accumulators stalls at **60% of peak**, because
  GCC folds B's loads into the FMAs. With 8 rows and measured cache blocks,
  the 8 × 3 tile reaches **328 GFLOP/s, 91% of peak**.
- Packing B into contiguous strips removes the remaining drop at
  power-of-two sizes: at N = 4096, **+60% for AVX2** and +8–18% for
  AVX-512 and NEON, flat from N = 1024 up.

## The problem

For N × N matrices, C(i,j) = Σₖ A(i,k) · B(k,j) costs N³ multiply-adds, or
2N³ flops: 137 Gflop at N = 4096. Each element of A and B is used N times,
so the arithmetic isn't the hard part; feeding it is. The matrices here are
row-major, with element (i,j) at offset i·N + j, so a row is contiguous and
consecutive elements of a column are N apart.

## The machines, measured

| One core | Apple M4 Max P-core (12 P + 4 E cores) | AMD Ryzen 9 9950X (Zen 5, 16 cores) |
|---|---|---|
| Clock, measured under load | 3.96–4.13 GHz (4.48–4.50 GHz in the register-tile runs) | 5.71 GHz |
| Vector registers | 32 × 128-bit (4 FP32) | 32 × 512-bit (16 FP32) with AVX-512 |
| L1 data cache | 128 KiB, 128-byte lines | 48 KiB, 64-byte lines |
| L2 cache | 16 MiB, shared by 6 cores | 1 MiB, private |
| Last-level cache | system-level cache, shared by the chip | L3, 32 MiB per 8 cores |
| FMA latency, measured | 3.3–3.5 cycles | 4.0 cycles |
| FMAs per cycle, measured | up to ~4 | 2 |
| FP32 peak | ~130 GFLOP/s (~144 at 4.49 GHz) | **362 GFLOP/s** (AVX2: 182) |
| FP64 peak | ~65 GFLOP/s (~72 at 4.49 GHz) | 180 GFLOP/s (AVX2: 91) |

The clock is measured with a chain of dependent integer adds, which run at
one per cycle on both cores. The M4's clock moves with the load on the
other cores: 3.94–3.99 GHz in part 2's measurements, 3.96–4.13 GHz here.
Cache sizes and line lengths are what the operating systems report
(`sysctl hw` on macOS, `lscpu` on Linux). FMA latency and throughput come
from [`fma_peak`](https://github.com/vdeviatkov/hpc-math-core/blob/main/benchmarks/experiments/fma_peak.cpp),
a loop of FMAs on C independent register accumulators with no memory
traffic. With one accumulator, each FMA waits for the previous one; with
more, they overlap until the FMA pipes are full:

| Independent accumulators → | 1 | 2 | 4 | 8 | 12 | 16 |
|---|--:|--:|--:|--:|--:|--:|
| Zen 5, AVX-512: FMAs per cycle | 0.25 | 0.50 | 1.00 | 1.83 | **1.98** | 1.98 |
| M4, NEON: FMAs per cycle | 0.30 | 0.58 | 1.22 | 2.01 | 2.81 | **3.46** |

*Vector FMA instructions completed per cycle, FP32, against the number of
independent accumulators in the loop.*

Zen 5 retires two 512-bit FMAs per cycle with a latency of exactly 4
cycles, so 8 accumulators come close and 12 reach the full rate. The M4
core has four 128-bit FMA pipes and a shorter latency, 3.3–3.5 cycles, and
it needs 16 accumulators to come near its peak (3.97 FMAs per cycle
measured in FP64 with 20). The two cores get their throughput in different
ways: Zen 5 from wide vectors, the M4 from more pipes. Zen 5 still does
twice the FP32 work per cycle (2 × 16 lanes against 4 × 4) and, with its
higher clock, nearly three times the GFLOP/s.

That rule, **accumulators ≥ latency × pipes**, shapes every fast kernel
below, and the SME2 and GPU kernels in the rest of the series too.

## Step 1: the textbook loop — 0.4 GFLOP/s

```cpp
// Simplified from gemm_naive: square N × N matrices in row-major float arrays
void gemm_naive(const float* A, const float* B, float* C, int N) {
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j) {
            float acc = 0;
            for (int k = 0; k < N; ++k)
                acc += A[i*N + k] * B[k*N + j];   // B walks down a column
            C[i*N + j] = acc;
        }
}
```

Code: [`gemm_naive`](https://github.com/vdeviatkov/hpc-math-core/blob/c0e9ac67e53a21632f342b3bcdb2dd319901c296/src/gemm/naive.hpp#L50-L69).

The inner loop reads A along a row, which is contiguous, and B down a
column, N elements apart. Every B(k,j) is on a different cache line, and
the line holding B(k,j) is needed again for B(k,j+1) only after the loop
has touched N other lines: 256 KiB at N = 4096 on Zen 5, 512 KiB on the
M4, more than either L1. This causes frequent cache misses in the inner loop.

| GFLOP/s, FP32 | N = 64 | 256 | 1024 | 4096 |
|---|--:|--:|--:|--:|
| Zen 5 | 15.8 | 3.4 | 0.57 | 0.42 |
| M4 | 8.9 | 2.5 | 2.1 | 0.59 |

At N = 64 the whole problem fits in L1 and the loop is merely slow. Throughput falls sharply as N grows. At N = 4096 one FP32 multiplication takes about 328 s
on Zen 5 (312 s for FP64), and FP32 and FP64 run at the same speed, 0.42
and 0.44 GFLOP/s: element width doesn't matter to a loop that waits on
memory. Vector instructions can't fix it either, because the limit is the
column walk through B, not the arithmetic.

## Step 2: loop order — 52–73× faster

Swapping the two inner loops makes the innermost loop walk along rows.
C now accumulates across the k loop, so it has to be zeroed first:

```cpp
// Simplified from gemm_reordered: square N × N matrices in row-major float arrays
void gemm_reordered(const float* A, const float* B, float* C, int N) {
    std::fill(C, C + N*N, 0.0f);                   // the loop accumulates into C
    for (int i = 0; i < N; ++i)
        for (int k = 0; k < N; ++k) {
            const float a = A[i*N + k];            // fixed for the whole j loop
            for (int j = 0; j < N; ++j)
                C[i*N + j] += a * B[k*N + j];      // B and C: contiguous rows
        }
}
```

Code: [`gemm_reordered`](https://github.com/vdeviatkov/hpc-math-core/blob/c0e9ac67e53a21632f342b3bcdb2dd319901c296/src/gemm/reordered.hpp#L51-L69).

B and C are now read along rows, so every byte of every cache line is used,
the hardware prefetcher can run ahead, and the compiler vectorises the
inner loop by itself (both compilers, at `-O3`):

| GFLOP/s, FP32 | N = 64 | 256 | 1024 | 4096 | ×naive at 4096 |
|---|--:|--:|--:|--:|--:|
| Zen 5 | 50.4 | 93.9 | 70.2 | 30.5 | 73× |
| M4 | 82.6 | 31.0 | 31.6 | 30.7 | 52× |

Two limits remain. Each multiply-add now also loads and stores an element
of C, so the loop moves three values per FMA; on the M4 it sits at about
one 128-bit FMA per cycle from N = 256 on. And for large N, a row of C and
the whole of B no longer stay cached between uses. At N = 4096 the k loop
streams all of B (64 MiB) from memory again for every row of A, and Zen 5
falls to 30 GFLOP/s.

## Step 3: cache blocking

Tiling the three loops into 64 × 64 blocks
([`gemm_blocked`](https://github.com/vdeviatkov/hpc-math-core/blob/c0e9ac67e53a21632f342b3bcdb2dd319901c296/src/gemm/blocked.hpp#L69-L99))
keeps the working set of the inner loops at 3 × 64 × 64 elements (48 KiB
in FP32) whatever N is, so each tile of B is reused from cache by 64 rows
of A:

| GFLOP/s, FP32 | N = 64 | 256 | 1024 | 4096 |
|---|--:|--:|--:|--:|
| Zen 5 | 48.9 | 47.8 | 46.0 | **42.5** |
| M4 | 83.0 | 80.5 | 41.1 | 28.8 |

On Zen 5 throughput is now flat, 1.4× the reordered loop at N = 4096, but
at N = 256 it's half the reordered loop's speed. Counted with `perf`, it
executes 2.8× the instructions per flop of the reordered loop (0.44 against
0.16), at an IPC of 3.9 and with the same L1 misses. The short 64-element
inner loops cost instructions, not memory traffic
([data](https://github.com/vdeviatkov/hpc-math-core/blob/main/docs/experiments/zen5-counters/blocked_vs_reordered.txt)).

On the M4 it's fast up to N = 256 and then decays, ending below the
reordered loop at N = 4096. The 64 rows of each B tile are N elements
apart, but the row-stride penalty the M4's micro-kernel shows in isolation
is small (7% at 4 KiB), so the stride alone doesn't explain the decay, and
this article didn't track it down further. Either way, the inner loop
hasn't changed: a load, an FMA and a store of C per vector.

## Step 4: a register tile

Register tiling keeps a block of C in **registers** for the whole k
loop. For example, a kernel can compute 8 rows × 32 columns of C at once. At each k
it loads 32 consecutive values of row k of B as two vectors, broadcasts the
8 values A(i..i+7, k), and adds their outer product into 16 vector
accumulators:

```cpp
// AVX-512, FP32: C(8 × 32) += A(8 × kc) · B(kc × 32), C held in 16 ZMM registers.
// This is vector_micro<Zmm<float>, 8, 2> written out for one tile shape.
void micro_8x32(const float* A, std::size_t lda, const float* B, std::size_t ldb,
                float* C, std::size_t ldc, std::size_t kc) {
    __m512 acc[8][2];
    for (int r = 0; r < 8; ++r) {                             // C into registers, once
        acc[r][0] = _mm512_loadu_ps(C + r*ldc);
        acc[r][1] = _mm512_loadu_ps(C + r*ldc + 16);
    }
    for (std::size_t k = 0; k < kc; ++k) {
        const __m512 b0 = _mm512_loadu_ps(B + k*ldb);         // B(k, 0 .. 15)
        const __m512 b1 = _mm512_loadu_ps(B + k*ldb + 16);    // B(k, 16 .. 31)
        for (int r = 0; r < 8; ++r) {                         // unrolled by the compiler
            const __m512 a = _mm512_set1_ps(A[r*lda + k]);    // broadcast A(r, k)
            acc[r][0] = _mm512_fmadd_ps(a, b0, acc[r][0]);
            acc[r][1] = _mm512_fmadd_ps(a, b1, acc[r][1]);
        }
    }
    for (int r = 0; r < 8; ++r) {                             // and back to memory, once
        _mm512_storeu_ps(C + r*ldc,      acc[r][0]);
        _mm512_storeu_ps(C + r*ldc + 16, acc[r][1]);
    }
}
```

Code: the micro-kernel
[`vector_micro<Ops, R, V>`](https://github.com/vdeviatkov/hpc-math-core/blob/c0e9ac67e53a21632f342b3bcdb2dd319901c296/src/gemm/simd.hpp#L110-L141),
written once like the loop above for every ISA, with the tile's R rows and
V vectors as template parameters. `Ops` supplies the instructions:
[`Q<T>`](https://github.com/vdeviatkov/hpc-math-core/blob/c0e9ac67e53a21632f342b3bcdb2dd319901c296/src/gemm/neon.hpp#L49-L66),
[`Ymm<T>`](https://github.com/vdeviatkov/hpc-math-core/blob/c0e9ac67e53a21632f342b3bcdb2dd319901c296/src/gemm/avx2.hpp#L33-L39) or
[`Zmm<T>`](https://github.com/vdeviatkov/hpc-math-core/blob/c0e9ac67e53a21632f342b3bcdb2dd319901c296/src/gemm/avx512.hpp#L50-L56),
for FP32 or FP64. The blocked driver
[`gemm_simd_blocked`](https://github.com/vdeviatkov/hpc-math-core/blob/c0e9ac67e53a21632f342b3bcdb2dd319901c296/src/gemm/simd.hpp#L268-L302) calls it once per register tile,
through [`row_strip`](https://github.com/vdeviatkov/hpc-math-core/blob/c0e9ac67e53a21632f342b3bcdb2dd319901c296/src/gemm/simd.hpp#L193-L211), which also handles the edges.

Per k step that's 2 vector loads and 8 broadcasts for 16 FMAs, against a
load, a store and a load per FMA in step 2. C is loaded once before the
loop and stored once after it, every kc = 256 steps. Around the
micro-kernel, a three-level blocking like step 3's keeps the A and B blocks
in cache (its sizes are chosen [below](#cache-blocks-measured-too)). The
tiles used:

| Kernel | Register tile of C | Accumulators | Registers used |
|---|---|--:|--:|
| NEON, FP32 / FP64 | 6 × 16 / 6 × 8 (6 rows × 4 vectors) | 24 | 29 of 32 |
| AVX2, FP32 / FP64 | 6 × 16 / 6 × 8 (6 rows × 2 vectors) | 12 | 15–16 of 16 |
| AVX-512, FP32 / FP64 | 8 × 48 / 8 × 24 (8 rows × 3 vectors) | 24 | 28 of 32 |

How each shape was chosen is explained below, and every shape measured is
in [docs/kernels](https://github.com/vdeviatkov/hpc-math-core/blob/main/docs/kernels/README.md).

This is an outer product computed with vector FMAs: 8 values of A times 32
values of B, 256 multiply-adds per k step. [Part 2](sme2-gemm.md) of this
series runs the same idea on Apple M4's SME2 unit, whose `FMOPA`
instruction computes a 16 × 16 FP32 outer product in one step.

### Why the tile has 8 rows: a code-generation trap

A 4 × 2 AVX-512 tile has 8 accumulators, which the FMA measurement says is
enough for 92% of peak. In the full multiplication it runs at 60% (219.3
GFLOP/s at N = 256). To find out why,
[`simd_microkernel`](https://github.com/vdeviatkov/hpc-math-core/blob/main/benchmarks/experiments/simd_microkernel.cpp)
runs the micro-kernel alone, on data that stays in L1, with different
numbers of rows:

| Zen 5, AVX-512 FP32, L1-resident | Accumulators | GFLOP/s | % of peak |
|---|--:|--:|--:|
| 4 rows × 2 vectors | 8 | 142.5 | 39% |
| 6 rows × 2 vectors | 12 | 345.5 | 95% |
| 8 rows × 2 vectors | 16 | **349.5** | **97%** |
| 12 rows × 2 vectors | 24 | 349.1 | 96% |

The 4-row kernel is far slower than its accumulators allow, and the machine
code shows why. For 4 rows, GCC 13 folds the loads of B into the FMAs as
memory operands:

```text
vfmadd231ps  (%rdx),%zmm11,%zmm2       # B(k, j..j+15) loaded again
vfmadd132ps  0x40(%rdx),%zmm7,%zmm11   # B(k, j+16..j+31) loaded again
vfmadd231ps  (%rdx),%zmm10,%zmm1       # … and again for every row
```

Every FMA loads its vector of B again: 8 loads of B plus 4 broadcasts per k
step for 8 FMAs, 12 loads where 6 would do. Zen 5 can do at most two vector
loads per cycle (measured with a loop of independent L1 loads: 2.0 per
cycle at 128, 256 and 512 bits,
[`x86_load_ports`](https://github.com/vdeviatkov/hpc-math-core/blob/main/benchmarks/experiments/x86_load_ports.cpp)),
so such a k step can't take fewer than 6 cycles, while its 8 FMAs need only 4. Measured, it takes 6.7 cycles in the library kernel, right at the load
bound, and 10.2 in the isolated micro-kernel, which the load bound alone
doesn't explain. Either way, the loads set the pace, not the FMA units.
With 6 or more rows the compiler loads B into registers once per k step (4
loads per two steps), and every FMA works on registers only.

So every fast tile has at least 6 rows. In the full multiplication (the
tile sweep at the cache blocks chosen [below](#cache-blocks-measured-too),
[docs/kernels/avx512.md](https://github.com/vdeviatkov/hpc-math-core/blob/main/docs/kernels/avx512.md)):

| `gemm_simd_blocked<Zmm>`, GFLOP/s | N = 256 | 512 | 1024 | 4096 |
|---|--:|--:|--:|--:|
| FP32, 4 × 2 tile | 219.3 | 215.7 | 141.8 | 134.6 |
| FP32, 8 × 2 tile | **328.1** | **324.7** | **282.1** | **228.4** |
| FP64, 4 × 2 tile | 106.7 | 70.7 | 69.4 | 67.6 |
| FP64, 8 × 2 tile | **160.5** | **141.2** | **115.7** | **116.2** |

### The same tile on the M4: too few accumulators

On the M4 the 4 × 2 tile is slow for a different reason. AArch64's `FMLA`
has no memory operand, so the folding above can't happen: B is loaded into
registers once per k step whatever the tile. The limit is FMA latency
instead. Each accumulator is updated once per k step, and an FMA has to
wait 3.3–3.5 cycles for the previous FMA into the same accumulator. So a k
step can't be shorter than one FMA latency, however few FMAs it holds.
With 8 accumulators that's 8 FMAs per ~4 cycles, about half of the 4 per
cycle the core can issue. More rows put more independent FMAs into the
same latency window:

| M4 NEON FP64 micro-kernel, B in L1 | Accumulators | Cycles per k step | FMAs per cycle | GFLOP/s | % of peak |
|---|--:|--:|--:|--:|--:|
| 4 rows × 2 vectors | 8 | 4.27 | 1.87 | 33.6 | 47% |
| 6 rows × 2 vectors | 12 | 4.67 | 2.57 | 46.1 | 64% |
| 8 rows × 2 vectors | 16 | 4.89 | 3.27 | 58.6 | 82% |
| 10 rows × 2 vectors | 20 | 5.80 | **3.45** | **61.9** | **86%** |
| *Peak: 4 FMAs × 2 lanes × 2 flops × 4.48 GHz* | | | *4.00* | *71.7* | *100%* |

*Data: [tile-sweeps](https://github.com/vdeviatkov/hpc-math-core/blob/main/docs/experiments/tile-sweeps/README.md), at the 4.48 GHz clock measured during the run.*

Doubling the rows from 4 to 8 nearly doubles the throughput, because the k
step grows only from 4.27 to 4.89 cycles while its work doubles. Past 16
accumulators the gain is small: 10 rows add 6%, as the core gets close to
its 4 FMAs per cycle. The same reasoning gives the NEON default tile, 6
rows × 4 vectors with 24 accumulators
([docs/kernels/neon.md](https://github.com/vdeviatkov/hpc-math-core/blob/main/docs/kernels/neon.md)).

### The AVX2 tile: 6 rows, chosen by measurement

For AVX2, a 4 × 2 tile has 8 accumulators, exactly Zen 5's FMA latency ×
pipes with no margin, and it reaches 83% of the AVX2 peak. Which tile is
best is a trade-off between three things an R × V tile (R rows of A, V
vectors of B) fixes:

- **Independent accumulators, R·V.** At least 8 on Zen 5, and 12 for the
  full rate.
- **Registers, R·V + V + 1.** The accumulators, the V vectors of B that
  live for the whole k step, and one broadcast of A, which feeds its V FMAs
  and is then dead. AVX2 has 16 YMM registers.
- **B traffic, 32 / R bytes per FMA in FP32.** B is the operand that comes
  from L2. During the inner j loop, the same R × 256 piece of A (4–6 KiB)
  serves 16 calls in a row and stays in L1, while each call reads a
  different 256 × 16 strip of B, 16 KiB, out of a 256 KiB block that L1
  can't hold. Every row added to the tile reuses each B load once more.

A 6 × 2 tile needs about 15 vector registers: 12 accumulators, two B
vectors and one A broadcast. A 2 × 6 tile has the same 12 accumulators but
needs about 19 registers under this schedule. Six rows also reuse each B
vector six times rather than twice. That makes 6 × 2 a better fit for
AVX2's 16 registers; the generated code and measurements decide the final
choice.

Here, rows × vectors describes the register layout, not the scalar output
shape. An AVX2 vector holds eight FP32 values, so 6 × 2 computes a 6 × 16
block of C.

Measured on the whole multiplication: the library kernel
`gemm_simd_blocked<Ymm, R, V, …>` with each shape (`bench_gemm`'s
`Avx2Tile` benchmarks, built for 16 YMM registers, x86-64-v3, at the
default cache block; FP32 GFLOP/s, median of 3; all shapes and FP64 are in
[docs/kernels/avx2.md](https://github.com/vdeviatkov/hpc-math-core/blob/main/docs/kernels/avx2.md)):

| Tile | Accumulators | N = 256 | 1024 | 4096 |
|---|--:|--:|--:|--:|
| 4 × 2 | 8 | 152.1 | 93.5 | 81.2 |
| 2 × 4 (same accumulators, twice the B traffic) | 8 | 135.3 | 61.9 | 61.2 |
| 8 × 1 | 8 | 146.1 | 92.2 | 78.1 |
| 5 × 2 | 10 | 162.7 | 112.5 | 93.2 |
| **6 × 2** | **12** | **170.8** | **128.4** | 103.8 |
| 4 × 3 | 12 | 155.6 | 109.4 | 97.1 |
| 3 × 4 | 12 | 155.5 | 113.2 | **108.6** |
| 7 × 2 (needs 17 registers: spills) | 14 | 99.2 | 96.4 | 91.0 |

6 × 2 needs 15 registers and doesn't spill (GCC 13 alternates two
broadcast registers and uses all 16). 7 × 2 needs 17 and spills
accumulators to the stack in the inner loop. At N = 4096, 3 × 4 is 4.6%
ahead of 6 × 2, but at N ≤ 1024 6 × 2 leads it by 10–13%. With the 32
registers of the native Zen 5 build, 7 × 2 doesn't spill and is 9–12%
faster at N ≥ 1024, but 6 × 2 is kept because it's the fastest shape that
never spills on an AVX2-only CPU. The
native build (32 YMM registers on Zen 5, the build every other table here
uses) gives the same ranking: 6 × 2 is 14–35% faster than 4 × 2 from
N = 256 up.

### AVX-512 and NEON, swept the same way

The register tile is a template parameter in every family, so `bench_gemm`
sweeps the AVX-512 and NEON kernels over 10 shapes each as well
([docs/kernels](https://github.com/vdeviatkov/hpc-math-core/blob/main/docs/kernels/README.md)
has all of them).

**AVX-512: 8 × 3.** The rule from the trap above holds across the sweep.
Every shape with 4 or fewer rows (4 × 2, 2 × 4, 4 × 4) has GCC fold the B
loads into the FMAs, and runs 20–65% behind the best shape at N ≤ 512. Of
the rest, a third vector on the 8-row tile pays off where B's rows are
4 KiB apart and B comes from L2:

| `gemm_simd_blocked<Zmm>`, GFLOP/s | N = 256 | 512 | 1024 | 4096 |
|---|--:|--:|--:|--:|
| FP32, 8 × 2 tile | **328.1** | 324.7 | 282.1 | 228.4 |
| FP32, 8 × 3 tile | 325.5 | **328.8** | **315.1** | **294.4** |
| FP64, 8 × 2 tile | 160.5 | 141.2 | 115.7 | 116.2 |
| FP64, 8 × 3 tile | **162.1** | **158.9** | **151.2** | **144.2** |

8 × 3 uses 28 of the 32 registers, and it's what the library kernel uses.
Counted with `perf`, the third vector doesn't reduce L1 misses where it
helps most (FP32 N = 1024). Instead it cuts L1 TLB misses by 35–39% and
load-queue stall cycles by 55–69%. Each micro-kernel call walks 256 rows
of B, each in its own 4 KiB page, and 8 × 3 does 1.5× the FMAs per page
walked
([data](https://github.com/vdeviatkov/hpc-math-core/blob/main/docs/experiments/zen5-counters/third_vector.txt)).

The folding of B into the FMAs is GCC's doing. Clang 18 keeps B in
registers in every shape: with Clang, 4 × 2 runs 31% faster at N = 256
(287 against 219 GFLOP/s), while 8 × 3 runs the same with both compilers.

**NEON: 6 × 4, and `LDR` instead of `LD1R`.** On the M4, the way A is
loaded matters. For `vdupq_n_f32` + `vfmaq_f32`, Clang broadcasts A with
`LD1R` (load and replicate), one per row per k step, and the 6 × 4 tile is
then slower than 4 × 4. Loading A with a plain `LDR` and multiplying by
element (`FMLA v.4s, v.4s, v.s[0]`) fixes it. This is the whole FP32 NEON
instruction set,
[`Q<float>`](https://github.com/vdeviatkov/hpc-math-core/blob/c0e9ac67e53a21632f342b3bcdb2dd319901c296/src/gemm/neon.hpp#L49-L66)
(the GCC/Clang branch; other compilers fall back to `vld1_dup_f32`):

```cpp
template <> struct Q<float> {
    using V = float32x4_t;   // a vector of B or C: 4 FP32 lanes
    using S = float32x2_t;   // A(i, k), in lane 0
    static V load(const float* p) { return vld1q_f32(p); }
    static void store(float* p, V v) { vst1q_f32(p, v); }
    static S load_a(const float* p) {
        S x;
        asm("ldr %s0, %1" : "=w"(x) : "m"(*p));   // plain LDR: from intrinsics, Clang emits LD1R
        return x;
    }
    static V fma(S a, V b, V acc) { return vfmaq_lane_f32(acc, b, a, 0); }  // FMLA by element
};
```

Alternating runs of the same 6 × 4 tile with each load, at N = 256:

| 6 × 4 tile, GFLOP/s | FP32 | FP64 |
|---|--:|--:|
| A broadcast with `LD1R` | 94.7 | 47.2 |
| A loaded with `LDR`, FMA by element | **123.2** | **61.4** |

With `LDR`, 6 × 4 (24 accumulators, 29 of 32 registers) is the fastest
shape from N = 256 up in both types. In FP32, Clang turns every intrinsic
form back into `LD1R`, which is why the load above is inline assembly; in
FP64, `vld1_f64` already compiles to a plain `LDR`.

### Cache blocks, measured too

The three cache-block sizes, TileM rows of A × TileK steps of k × TileN
columns of B, are template parameters as well, and `bench_gemm` sweeps 112
blocks per family
([docs/kernels/blocks.md](https://github.com/vdeviatkov/hpc-math-core/blob/main/docs/kernels/blocks.md)).
Each dimension has a different job in the loop order of the driver,
[`gemm_simd_blocked`](https://github.com/vdeviatkov/hpc-math-core/blob/c0e9ac67e53a21632f342b3bcdb2dd319901c296/src/gemm/simd.hpp#L268-L302):

```text
for i_blk (TileM rows of A and C)
  for k_blk (TileK steps of k)
    for j_blk (TileN columns of B and C)
      for i in the block, R rows at a time            (row strip)
        for j in the block, V vectors at a time       (column tile)
          vector_micro: C(R × V·W) += A(R × TileK) · B(TileK × V·W)
```

- **TileK × TileN sets the size of the B block.** Every R-row strip of an
  i-block reads that block, so it should be reused from L2 across row
  strips.
- **R × TileK sets the size of the A strip.** The same strip serves the
  successive column-tile calls within a j-block. At the defaults it's small
  enough for L1, even though the whole B block isn't.
- **TileM sets how many row strips share B.** Making it larger means fewer
  repeated fetches of B from beyond L2. The chosen value comes from where
  performance plateaus in the sweep, not from requiring the whole A block
  and C block to fit alongside B.
- **TileK also sets how often C moves.** C stays in registers for TileK
  steps, so a longer K block means fewer accumulator reloads and stores,
  but larger operand working sets. Cache capacity, bandwidth and stride
  conflicts limit how far that helps.

For the chosen AVX2 FP32 block, **384 × 256 × 256**, with its 6 × 2
register tile:

| Working set | Size | Intended reuse |
|---|---:|---|
| B block: 256 × 256 floats | 256 KiB | L2, across 64 groups of six rows |
| A strip: 6 × 256 floats | 6 KiB | L1, across the 16 column-tile calls of a j-block |
| C micro-tile: 6 × 16 floats | 12 vector registers | Registers, throughout the 256-step k loop |

These are what the blocking aims for, not guarantees: associativity, row
stride, other data and the machine all affect what actually stays cached.
The cache model narrows the candidates, and the sweep picks the final
sizes.

Two rules came out of it:

- **Tall blocks of A.** The outermost loop runs over blocks of TileM rows
  of A, and each one sweeps the whole of B, so B is read M / TileM times in
  all: 64 times with 64-row blocks at N = 4096, 11 times with 384-row
  blocks. Once B no longer fits in the last-level cache (N = 4096: 64 MiB
  in FP32), that traffic sets the pace, and every doubling of TileM helps
  until about 384–512 rows. At N ≤ 1024, TileM makes no difference.
- **A block of B within half of Zen 5's L2.** The B block, TileK × TileN,
  is reused by every row strip of the A block. Up to 512 KiB it stays in
  the 1 MiB L2; at 1 MiB it doesn't, and the kernel loses 11–27%. For
  AVX-512 FP64, 256 × 512 doubles would be exactly 1 MiB, so its TileN is
  256. On the M4, whose L2 is 16 MiB, the B block size makes no difference.

| Family | Default block | N = 4096 FP32, 64-row block → default | N = 4096 FP64, 64-row block → default |
|---|---|--:|--:|
| AVX-512 | 512 × 256 × 512 FP32, × 256 FP64 | 229.1 → **293.7** | 95.9 → **143.5** |
| AVX2 | 384 × 256 × 256 FP32, × 128 FP64 | 94.7 → **105.1** | 47.8 → **53.5** |
| NEON | 384 × 256 × 256 | 91.5 → **100.8** | 45.9 → **49.9** |

Stage 2 of the sweep, three interleaved runs. The 64-row blocks are
64 × 256 × 256 (AVX-512: 64 × 256 × 512) in both types
([block-sweeps](https://github.com/vdeviatkov/hpc-math-core/tree/main/docs/experiments/block-sweeps)).
At N = 1024, where TileM makes no difference, the smaller FP64 block of B
alone lifts AVX-512 FP64 by 22% (123.5 → 150.3).

### What the register tile reaches

The library kernels with their default tiles and blocks, median of three
runs:

| GFLOP/s, FP32 | N = 64 | 256 | 512 | 1024 | 4096 |
|---|--:|--:|--:|--:|--:|
| Zen 5, AVX-512, 8 × 3 | 297.7 | 324.4 | **327.9** | 312.8 | 294.7 |
| Zen 5, AVX2, 6 × 2 | 166.6 | **171.7** | 169.7 | 126.9 | 105.6 |
| M4, NEON, 6 × 4 ¹ | 122.4 | 122.9 | **123.8** | 121.2 | 102.1 |

| GFLOP/s, FP64 | N = 64 | 256 | 512 | 1024 | 4096 |
|---|--:|--:|--:|--:|--:|
| Zen 5, AVX-512, 8 × 3 | 153.0 | **162.0** | 157.7 | 151.0 | 145.0 |
| Zen 5, AVX2, 6 × 2 | **82.8** | 81.9 | 62.3 | 54.8 | 53.8 |
| M4, NEON, 6 × 4 ¹ | 62.1 | **62.2** | 61.0 | 59.5 | 51.0 |

Sources: [`bench_zen5_defaults.csv`](https://github.com/vdeviatkov/hpc-math-core/blob/main/docs/experiments/block-sweeps/bench_zen5_defaults.csv)
and [`bench_m4_defaults.csv`](https://github.com/vdeviatkov/hpc-math-core/blob/main/docs/experiments/block-sweeps/bench_m4_defaults.csv).
¹ No core clock was recorded for this run. The M4's register-tile runs
measured 4.48–4.50 GHz, against 3.96–4.13 GHz for the scalar M4 numbers in
this article (including the scalar bars in the chart below).

![FP32 GEMM on one Zen 5 core, N = 512](assets/simd-zen5.svg)

![FP32 GEMM on one Apple M4 P-core, N = 512](assets/simd-m4.svg)

At its best size, the AVX-512 kernel runs at **91% of the core's FP32 peak
and 90% of FP64** (of the measured 362 / 180), AVX2 at 94% / 91%, and NEON
at 86% / 87% (of ~144 / ~72 GFLOP/s at 4.49 GHz). The summary in
[docs/benchmarks.md](https://github.com/vdeviatkov/hpc-math-core/blob/main/docs/benchmarks.md#summary-efficiency-against-peak)
divides by the theoretical peaks (365 / 183 for AVX-512) and quotes a
different run (the packed-B comparison) at N = 256 and 4096, so its
percentages are up to two points lower. Against the textbook loop at
N = 4096, the AVX-512 kernel is 704× faster in FP32.

## Step 5: pack B

Code: [`gemm_simd_packed<Ops, …>`](https://github.com/vdeviatkov/hpc-math-core/blob/c0e9ac67e53a21632f342b3bcdb2dd319901c296/src/gemm/simd.hpp#L679-L685), which runs the
GotoBLAS driver [`gemm_kgroup`](https://github.com/vdeviatkov/hpc-math-core/blob/c0e9ac67e53a21632f342b3bcdb2dd319901c296/src/gemm/simd.hpp#L562-L614) with the FP32/FP64
micro-kernel. The driver and the packing routine are shared with the
low-precision kernels of part 5.

The register-tile kernels of Step 4 read B in place, and they slow down
when B's rows are a power of two apart: AVX2 at FP32 N = 1024 and FP64
N = 512 (both a 4 KiB row stride), and AVX-512 by 5% at FP32 N = 1024.
Rows that far apart map to the same few cache sets and evict each other
before they're reused; [part 3](sme2-cache-associativity.md#the-same-experiment-on-amd-zen-5)
measures these conflicts on this core. Copying each strip of B into a
contiguous buffer removes them, and that's this step.

Every SIMD kernel in this series, including the 16- and 8-bit ones of
[part 5](lowp-gemm.md), has the same inner step: load a few vectors of a
row of B, broadcast one element of A per row of the tile, and multiply-add
into R × V accumulators. The low-precision kernels have to pack B, because
their dot-product instructions need G consecutive k of one column in each
32-bit lane, and row-major B doesn't store them that way. The FP32 kernels
don't have to: a row of B is already V contiguous vectors, exactly the
layout the FMA wants. Here packing B is purely about the caches.

The packed kernels keep the micro-kernel and the register tile, and change
two things:

1. **B's layout.** Each Kc × Nc block of B is copied into strips one tile
   wide (V·W columns: 48 floats for AVX-512, 16 for AVX2 and NEON) and kc
   rows deep, stored contiguously
   ([`pack_b`](https://github.com/vdeviatkov/hpc-math-core/blob/c0e9ac67e53a21632f342b3bcdb2dd319901c296/src/gemm/simd.hpp#L364-L391)). Inside a strip, row k + 1 follows row k
   directly instead of N elements later, so no value of N can fold the
   strip onto a few cache sets.
2. **The loop order (GotoBLAS).** The B block is copied once and then
   serves every row block of A. Inside, one strip is reused by every R-row
   tile of the A block before the next strip is touched
   ([`gemm_kgroup`](https://github.com/vdeviatkov/hpc-math-core/blob/c0e9ac67e53a21632f342b3bcdb2dd319901c296/src/gemm/simd.hpp#L562-L614)).

```text
for jc: block of Nc columns
  for pc: block of Kc steps of k
    pack B(pc.., jc..) into strips          ← once, shared by all of A
    for ic: block of Mc rows of A           (A read in place)
      for jr: one strip                     ← kc × V·W, contiguous
        for ir: R rows → micro-kernel(A rows, strip, ldb = V·W)
```

The blocks were swept as in Step 4 (Mc × Kc × Nc, 36 combinations on Zen 5
and 45 on the M4). The defaults are 256 × 256 × 512 for AVX2,
128 × 512 × 512 for AVX-512 and 256 × 512 × 512 for NEON. The best ten
blocks of each Zen 5 grid are within 2.5% of each other. The sweep also shows that on AVX-512, Kc = 512 beats 256 by ~2%, even though a
512 × 48-float strip (96 KiB) is twice the size of L1. Once the rows are
contiguous, streaming the strip from L2 is fast enough.

Packed against in place, GFLOP/s (Zen 5: 3 runs, M4: 5 runs, medians):

| FP32 | N = 1000 | 1024 | 2000 | 2048 | 4000 | 4096 |
|---|--:|--:|--:|--:|--:|--:|
| Zen 5, AVX-512, in place | 250.6 | 311.5 | 308.2 | 301.6 | 309.8 | 294.2 |
| Zen 5, AVX-512, packed | **288.7** | 315.7 | 320.9 | 318.2 | 322.5 | **318.7** |
| Zen 5, AVX2, in place | 168.4 | 126.3 | 163.9 | 105.2 | 163.0 | 104.2 |
| Zen 5, AVX2, packed | 167.5 | **166.1** | 168.7 | **166.5** | 169.4 | **166.9** |
| M4, NEON, in place | 120.8 | 121.5 | 118.7 | 117.6 | 114.1 | 101.6 |
| M4, NEON, packed | 121.9 | 123.2 | 118.6 | 121.1 | 120.7 | **120.4** |

| FP64 | N = 1000 | 1024 | 2000 | 2048 | 4000 | 4096 |
|---|--:|--:|--:|--:|--:|--:|
| Zen 5, AVX-512, in place | 152.2 | 149.8 | 150.5 | 144.7 | 149.9 | 142.4 |
| Zen 5, AVX-512, packed | 155.6 | 154.5 | 155.0 | 154.3 | 154.2 | **152.2** |
| Zen 5, AVX2, in place | 83.9 | 54.7 | 81.0 | 53.4 | 81.5 | 53.6 |
| Zen 5, AVX2, packed | 83.2 | **81.8** | 82.9 | **82.0** | 82.6 | **81.3** |
| M4, NEON, in place | 59.0 | 59.1 | 54.8 | 51.6 | 54.1 | 50.5 |
| M4, NEON, packed | 59.2 | 59.8 | 59.1 | **58.8** | 58.7 | **58.5** |

- **The 4 KiB cliff is gone.** In place, AVX2 loses a quarter to a third of
  its speed whenever B's rows are a multiple of 4 KiB apart. Packed, it
  runs at 166–169 GFLOP/s FP32 and 81–83 FP64 at every size from 1000 to
  4096: **+32% to +60%** at the 4 KiB strides, and within 3% of its best
  small-N figure at N = 4096. Counted at N = 2048, packing cuts AVX2's L1
  misses 2.4× and its TLB misses 10×.
- **AVX-512 gains 3–8%** at N ≥ 2000, and 15% at N = 1000, where the
  in-place kernel is unusually slow (rows 4,000 B apart, just short of
  4 KiB). At N = 4096 it runs at 318.7 GFLOP/s, 88% of the measured peak,
  against 81% in place. Here the gain doesn't come from set conflicts.
  Counted, L1 and L2 misses are about the same in place and packed, while
  TLB misses fall 10× (packed strips are contiguous; in place, each row of
  a strip sits in a page of its own). The gain is the same at N = 2000 as
  at 2048.
- **NEON gains 16–19% at N = 4096**, and 8–16% in FP64 from N = 2000. On
  the M4 the FP64 gain at N = 2000 and 4000 is as large as at the powers of
  two, so the stride isn't the only thing the copy fixes there; the experiments did not
  isolate the other causes.
- **Small matrices pay for the copy.** At N = 64 the packed kernels run at
  0.87–0.95× the speed of the in-place ones, at N = 256 at 0.94–0.98×, and
  N = 512 is break-even. The copy and its buffer are inside the timed call.
  That's why the packed kernels are separate entry points, and the blocked
  kernels remain the defaults in the tables above.
- **Packing A as well doesn't help.** Copying the Mc × Kc block of A too,
  so a tile's rows are kc elements apart instead of K, runs at 0.95–1.00×
  of packing B alone on both machines. (That was measured with A copied
  row-major. The library packs A into R-row strips, which measured −3% to
  +10% against the row copy on Zen 5 and −0.5% to +4% on the M4;
  [blocks.md](https://github.com/vdeviatkov/hpc-math-core/blob/main/docs/kernels/blocks.md#packed-against-in-place).)

Data and method: [experiments/packed-b](https://github.com/vdeviatkov/hpc-math-core/tree/main/docs/experiments/packed-b),
[kernels/blocks.md](https://github.com/vdeviatkov/hpc-math-core/blob/main/docs/kernels/blocks.md#packed-b).

## What does not help

- **Wider vectors on a memory-bound loop.** Explicit AVX2, AVX-512 and NEON
  versions of the reordered loop
  ([`gemm_simd_reordered`](https://github.com/vdeviatkov/hpc-math-core/blob/c0e9ac67e53a21632f342b3bcdb2dd319901c296/src/gemm/simd.hpp#L221-L245)) run at or below the speed of
  the scalar one, which the compiler already vectorises.
- **Software prefetch**
  ([`gemm_blocked_prefetch`](https://github.com/vdeviatkov/hpc-math-core/blob/c0e9ac67e53a21632f342b3bcdb2dd319901c296/src/gemm/prefetch.hpp#L71-L110), and the `PfDist`
  parameter of [`gemm_simd_blocked`](https://github.com/vdeviatkov/hpc-math-core/blob/c0e9ac67e53a21632f342b3bcdb2dd319901c296/src/gemm/simd.hpp#L268-L302)).
  Prefetching A, B and C 2 to 16 register-tile strips ahead changes the
  register-tile kernels' throughput by −1% to +0.3% (Zen 5, AVX-512) and
  −3% to +0.2% (M4, NEON) at N = 256 to 1024. The hardware prefetchers
  already follow these streaming patterns.

## Correctness

The [test suite](https://github.com/vdeviatkov/hpc-math-core/blob/main/tests/test_gemm.cpp)
compares every kernel with the textbook loop in FP32 and FP64. It covers
32 base shapes, including empty matrices, rectangles, and sizes just below
and above vector and tile boundaries. Additional cases exercise remainder
rows, non-default register tiles, and packed kernels with blocks that end
partway through a strip.

An element passes if `|C − C_ref| ≤ tol · (1 + |C_ref|)`, with tol = 1e-4
for FP32 and 1e-10 for FP64. The tolerance allows for different summation
orders. Tests use the same `-ffast-math` build as the benchmarks; the
recorded runs pass on both machines.

## Limitations

- **One thread.** Both chips have 16 cores; this article is about what one
  core's vector units can do.
- **Two compilers, one version each.** Folding B's loads into the FMAs is
  GCC 13's choice for this loop. Another compiler or version may choose
  differently, which is why the kernel uses a tile that's fast either way.
- **The M4 ran with background load.** Two unrelated processes kept two
  cores busy during the scalar measurements, and Spotlight indexing and an
  IDE (load average 2–14) ran during the register-tile and block
  measurements. The core clock moved between 3.96 and 4.13 GHz from one
  program to the next in the scalar runs, and was 4.48–4.50 GHz in the
  register-tile runs. Treat M4 figures as ±5%, and compare across the two
  in cycles.
- **Hardware counters on Zen 5 only.** The Zen 5 explanations (B stride,
  the third vector, packed B, load ports) are counted with `perf`
  ([zen5-counters](https://github.com/vdeviatkov/hpc-math-core/tree/main/docs/experiments/zen5-counters)).
  macOS has no public counter API, so the M4 explanations rest on
  controlled experiments and on reading the generated machine code.

## Addendum: a third core, Cortex-A76

*Added December 2026.* The same NEON kernels on a Raspberry Pi 5
(Cortex-A76, 2.4 GHz, GCC 12.2) test how far the M4's choices carry. The
A76 has 2 FMA pipes and a 2-cycle accumulate latency: a peak of 38.4
GFLOP/s FP32, reached with only 4 accumulators. The 6 × 4 tile still
works, and on L1-resident packed data the micro-kernel runs at 91–95% of
peak. The M4's cache blocks do not carry over: at N = 4096 they leave the
packed kernel at 57% of peak FP32 and 23% FP64 on the A76's 512 KiB L2.
Blocks measured on the Pi raise that to 73% and 63%, and packing A as well
reaches 82%. Takeaway 2 holds with the A76's own numbers; the cache blocks
have to be measured per core
([benchmarks](https://github.com/vdeviatkov/hpc-math-core/blob/main/docs/benchmarks.md#raspberry-pi-5--cortex-a76-neon),
[data](https://github.com/vdeviatkov/hpc-math-core/tree/main/docs/experiments/pi5-neon)).

## Takeaways

1. **Loop order comes first.** The same arithmetic, in the order that
   walks rows, is up to 73× faster.
2. **Measure the FMA units, then count accumulators.** Latency × pipes is
   the minimum number of independent accumulators: 8–12 on Zen 5, 12–16 on
   the M4. Below that, a kernel can't reach peak, whatever else is right.
3. **Read the machine code.** On paper, the AVX-512 kernel had enough
   accumulators; the compiler's choice to load B again in every FMA held it
   at 60%. An 8-row tile fixes it: 91% of peak with 8 × 3 and measured
   blocks.
4. **Pack B when N is large.** Row-major B already suits the FP32
   micro-kernel, so the copy is purely for the caches. It's worth up to 60%
   at power-of-two N and costs a few percent below N = 512.
5. **The register tile is an outer product.** Every fast kernel in this
   series keeps a block of C in registers (or, on a matrix unit, in
   accumulator tiles) and adds outer products of a column of A and a row of
   B into it.

**Next:** [part 2](sme2-gemm.md) runs the same multiplication on Apple's
SME2 matrix unit, where one instruction is a 16 × 16 outer product and
packing B matters far more: unpacked, a power-of-two stride costs it two
thirds of its speed ([part 3](sme2-cache-associativity.md)).

## Reproduce

```bash
git clone https://github.com/vdeviatkov/hpc-math-core && cd hpc-math-core
cmake -B build -DCMAKE_BUILD_TYPE=Release          # add -DHPC_ENABLE_AVX512=ON on x86
cmake --build build --parallel
ctest --test-dir build
./build/benchmarks/fma_peak                        # FMA latency and throughput
./build/benchmarks/simd_microkernel                # the micro-kernel alone
./build/benchmarks/bench_gemm --benchmark_filter='^(Naive|Reordered|Blocked|Neon|Avx2|Avx512)(Reordered|Blocked|Packed)?/'
./build/benchmarks/bench_gemm --benchmark_filter='Tile'   # every register-tile shape
./build/benchmarks/bench_gemm --benchmark_filter='Block[0-9]'   # every cache block
./build/benchmarks/bench_gemm --benchmark_filter='Cmp/'        # packed B against in place
```

The kernels are in
[`src/gemm/`](https://github.com/vdeviatkov/hpc-math-core/tree/main/src/gemm)
(`naive.hpp`, `reordered.hpp`, `blocked.hpp`, `neon.hpp`, `avx2.hpp`,
`avx512.hpp`, `simd.hpp`). Raw data and method:
[experiments/cpu-simd](https://github.com/vdeviatkov/hpc-math-core/tree/main/docs/experiments/cpu-simd),
[tile-sweeps](https://github.com/vdeviatkov/hpc-math-core/tree/main/docs/experiments/tile-sweeps)
and [block-sweeps](https://github.com/vdeviatkov/hpc-math-core/tree/main/docs/experiments/block-sweeps).
