---
title: "Matrix Multiplication on GPUs: CUDA on an RTX 5080, Metal on an M4 Max"
description: "The same GEMM ladder on two GPUs: nine CUDA kernels on an RTX 5080 (3.7 to 120 TFLOP/s, 99% of cuBLAS) and six Metal kernels on an Apple M4 Max (1.2 to 13.7 TFLOP/s, 94% of MPS), with what carried over and what didn't."
date: 2026-10-15
series_part: 4
permalink: /articles/gpu-gemm.html
---
# Matrix multiplication on GPUs: CUDA on an RTX 5080, Metal on an M4 Max

*Measured on an NVIDIA GeForce RTX 5080 (Blackwell, sm_120) and on the
40-core GPU of an Apple M4 Max. The code is in
[hpc-math-core](https://github.com/vdeviatkov/hpc-math-core).*

> **Matrix multiplication, from SIMD to Tensor Cores** · 1. [SIMD on CPU cores](simd-gemm.md) · 2. [The SME2 matrix unit](sme2-gemm.md) · 3. [Cache-set conflicts](sme2-cache-associativity.md) · **4. GPUs: CUDA and Metal** (this article) · 5. [Low-precision formats](lowp-gemm.md)

The CPU articles got to about 1.6 TFLOP/s with one thread driving Apple's
matrix unit. A GPU has far more arithmetic than that, but getting it to do
useful work is mostly a question of where the operands come from.

This article builds the same matrix multiplication twice. On the RTX 5080
it takes nine CUDA kernels, from a one-liner to a TMA-fed Tensor Core
kernel that matches cuBLAS. On the M4 Max GPU it takes six Metal kernels,
ending within a few percent of Apple's MPS. Each kernel adds one idea, and
two of them make things slower. I kept those in, because they're the most
instructive part.

**Key results**

- **RTX 5080:** register tiling is the biggest step, 3.7 → 24.3 TFLOP/s.
  The best FP32 kernel reaches 29.8 TFLOP/s, 77% of cuBLAS SGEMM. Tensor
  Cores only pay off once the data layout is fixed: 22 TFLOP/s naively,
  108 with padding and pipelining, and **117–120 TFLOP/s (99% of cuBLAS
  FP16)** with TMA and a dedicated loader warp.
- **M4 Max GPU:** register tiling is again the biggest SIMT step (3×).
  Simdgroup matrices add another 1.7×, to **12.7 TFLOP/s, 86% of the
  measured FP32 peak and 94% of MPS**. fp16 inputs give 8–17% more, from
  moving fewer bytes, not from faster math.
- **What carried over:** register reuse, conflict-free on-chip memory,
  enough independent work per synchronisation. **What didn't:** an
  explicit shared-memory stage helps on Apple's GPU where it didn't on
  NVIDIA's, and the reverse holds for staging the matrix-unit operands.

## Two GPUs, one vocabulary

Both GPUs run threads in groups of 32 that execute in lockstep, and both
give a group of those a small, fast scratchpad it manages by hand. The
names differ:

| Concept | CUDA | Metal |
|---|---|---|
| Lockstep group of 32 threads | warp | simdgroup |
| Group of threads sharing a scratchpad | thread block | threadgroup |
| The scratchpad | shared memory | threadgroup memory |
| Barrier inside the group | `__syncthreads()` | `threadgroup_barrier()` |
| Small matrix multiply by a whole group | `mma.sync` / `wmma::` | `simdgroup_multiply_accumulate` |
| Fragment shape | 16 × 8 × 16 (fp16) | 8 × 8 × 8 |
| Vendor GEMM | cuBLAS | MPS (`MPSMatrixMultiplication`) |

The big hardware difference is the matrix unit. The RTX 5080 has Tensor
Cores, which do twice the FMA lanes' work per cycle in fp16. The M4's GPU
has no separate matrix unit: simdgroup matrices run on the ordinary FP32
ALUs, and fp16 runs at the FP32 rate. So on Apple's GPU, the matrix API is
a way to spend fewer instructions on operands, not a way to get more
flops.

## The machines, measured

| | RTX 5080 | M4 Max GPU |
|---|--:|--:|
| Cores | 84 SMs | 40 GPU cores |
| FP32 lanes per core | 128 | 128 |
| Resident threads per core | 1,536 | not published |
| On-chip scratchpad | 100 KiB per SM | 32 KiB per threadgroup (Metal limit) |
| Last-level cache | 64 MiB L2 | system-level cache, shared with the CPU |
| Memory | 16 GB, 256-bit bus; 812 GB/s measured copy | unified with the CPU; not measured here |
| **FP32 FMA peak, measured** | **59.7 TFLOP/s** | **14.9 TFLOP/s** |
| fp16 matrix peak, measured | 124.4 TFLOP/s (Tensor Cores) | 15.8 TFLOP/s (same ALUs) |
| FP64 | 0.82–0.96 TFLOP/s | none |

The peaks come from small kernels that only do FMAs on registers (and,
on the RTX, `mma.sync` and a 1 GiB copy): [`cuda_peak.cu`][cuda-peak] and
[`fma_peak`][m-fma-peak] in the Metal source. On the RTX 5080, the SM clock
moves with power, 2.83 GHz under FP32 load and 2.89–2.90 GHz otherwise.
On the M4 Max, `powermetrics` shows the GPU at its top clock, 1578 MHz,
during the peak runs, so the FP32 loop reaches 92% of the theoretical
40 × 128 × 2 × 1.578 GHz = 16.2 TFLOP/s and the fp16 loop 98%. As on the
RTX, the percentages below are of the measured peak.

The RTX's numbers say a kernel needs 74 flops per byte of DRAM traffic to
be compute-bound on the FMA cores (59.7 / 0.812), 153 on the Tensor Cores.
A 4096² FP32 GEMM does 683 flops per byte if each element crosses DRAM
once. So DRAM isn't the limit at this size on either GPU. What matters is
how often each element is re-read from cache and from the scratchpad.

### Occupancy, briefly

An NVIDIA SM keeps up to 48 warps resident and switches to a ready one
whenever another stalls on memory. How many fit, the *occupancy*, depends
on registers and shared memory per block. A block of 256 threads at 128
registers each needs 32,768 of the SM's 65,536 registers, so two blocks
fit: 16 of 48 warps, 33%. This number comes back below. Apple's GPU has
the same kind of counters (occupancy, unit utilization, cache hit rates);
for the Metal half they're recorded with Instruments
([`metal_session.py counters`][m-session], [data][metal-counters]).

### How the kernels are timed

Both sides time the GEMM alone, with A, B and C already in GPU-visible
memory and one untimed warm-up call first.

- **CUDA:** CUDA events around the launch
  ([`gemm_cuda_time_ms`][cu-time], [`bench_gemm_cuda.cpp`][bench-cuda]).
  PCIe transfers are excluded. At N = 4096 they would take ~12 ms, several
  times the GEMM, so these numbers describe data that already lives on the
  GPU. Throughput is CUDA 13.4 at each level's best tiles; counters are
  Nsight Compute (CUDA 13.2) at N = 4096 with `--clock-control none`.
- **Metal:** one command buffer of back-to-back dispatches, long enough to
  last ≥ 5 ms, timed by its `GPUStartTime`/`GPUEndTime`
  ([`gpu_seconds`][m-gpu-seconds], [`bench_gemm_metal.cpp`][bench-metal]).
  The memory is unified, so there's no transfer to exclude.

The laptop's GPU rate depends on its power state, so the Metal numbers are
taken in High Power mode on AC, after a warm-up, as the median of three
sessions with the GPU clock logged; the sessions agree within 4.1%
([script][m-session], [report][metal-report], [details][metal-clock]).

---

## Part I: CUDA on the RTX 5080

### Level 0: one thread per output — 3.7 TFLOP/s

Code: [`kernel_naive`][cu-naive].

```
# one thread per element of C; 16 × 16 threads per block
i = this thread's row,  j = this thread's column
if i or j is outside C: return
acc = 0
for k in 0 .. K-1:
    acc += A[i][k] * B[k][j]          # 2 loads per FMA, both from global memory
C[i][j] = acc
```

With 16 × 16 blocks, a warp covers two rows of 16 threads. They read the
same 16 elements of B and broadcast one A(i,k) each. The caches cope well
(L1 hits 87% of sectors, L2 94% of the rest). The problem is instructions:
every FMA needs two loads, and the FMA pipe is busy 13% of the time.

### Level 1: shared-memory tiles — 3.4 TFLOP/s, slower

Code: [`kernel_blocked`][cu-blocked].

Each block copies 16 × 16 tiles of A and B into shared memory and
computes from there, cutting global loads 16×:

```
# same threads as Level 0: one output each; (ty, tx) = position in the block
for each k-tile of 16:
    As[ty][tx] = A[i][k0 + tx]         # each thread copies one element of A
    Bs[ty][tx] = B[k0 + ty][j]         # ... and one of B
    __syncthreads()                    # tiles complete
    for p in 0 .. 15:
        acc += As[ty][p] * Bs[p][tx]   # still 2 loads per FMA, now from shared memory
    __syncthreads()                    # done reading before the next copy
```

It runs 9% *slower*. It
still issues two loads per FMA, now from shared memory, and adds two
barriers per 16 FMAs. Level 0's loads were already L1 hits, so nothing
was saved. Reuse has to happen in registers.

### Level 2: register tiling — 24.3 TFLOP/s

Code: [`kernel_reg_tile`][cu-reg-tile], inner loop [`tile_fma`][cu-tile-fma]
and [`fma_outer`][cu-fma-outer].

Each thread now owns an 8 × 8 block of C in 64 registers. A 256-thread
block covers 128 × 128 outputs and stages 128 × 32 / 32 × 128 tiles of A
and B. Per k step a thread reads 8 values of A, 8 of B, and does all 64
products:

```
# block: 128 × 128 tile of C, 256 threads
# thread: the 8 × 8 sub-tile starting at row tm, column tn
acc[8][8] = 0                                  # in registers
for each k-tile of BK = 32:
    copy A's 128 × 32 tile into As, transposed (As[k][m] = A[m][k])
    copy B's 32 × 128 tile into Bs              # all threads share the copying
    __syncthreads()
    for k in 0 .. 31:
        a[0..7] = As[k][tm .. tm+7]            # 8 shared loads
        b[0..7] = Bs[k][tn .. tn+7]            # 8 shared loads
        for m in 0..7, n in 0..7:
            acc[m][n] += a[m] * b[n]           # 64 FMAs from 16 loads
    __syncthreads()
write acc to C
```

Storing A transposed makes a thread's 8 values of A contiguous, like its 8
values of B.

This is the CPU articles' micro-kernel, written for one thread. Each
shared-memory load now feeds four FMAs instead of half of one: **6.6×
Level 0**, the biggest step in the ladder.

What still holds it back (profiled at BK 16, 3% slower than BK 32):
128 registers per thread allow two blocks per SM (33% occupancy), the FMA
pipe is busy 50% of the time, and 47% of shared-load wavefronts are bank
conflicts, because lanes reading `Bs[k][tn + n]` with `tn` 8 floats apart
land in the same bank every fourth lane.

How the tiles get *loaded* matters too. If consecutive threads load
consecutive rows of A, a warp touches 32 different cache lines. Having
them load consecutive elements of a row (coalesced) and transposing on the
store to shared memory made this level 27% faster and the next one 36%.

### Level 3: double buffering — 26.6 TFLOP/s

Code: [`kernel_double_buf`][cu-double-buf], pipeline helper
[`cp_async_pipeline`][cu-pipeline].

Two shared-memory buffers alternate: compute on tile k while tile k + 1
is copied in with `cp.async`, which goes global → shared without passing
through registers or stalling the thread. +9%. The same helper drives
Level 7 too:

```
# STAGES shared-memory buffers (2 here); copies are cp.async, so they run
# in the background while the thread computes
start copying k-tiles 0 .. STAGES-2 into buffers 0 .. STAGES-2
for kt in 0 .. k_tiles-1:
    wait for this thread's copies of tile kt
    __syncthreads()           # now every thread's copies of tile kt have landed,
                              # and no thread still reads the buffer refilled next
    start copying tile kt + STAGES-1 into buffer (kt + STAGES-1) % STAGES
    run Level 2's inner loop on buffer kt % STAGES
```

With two buffers, the buffer refilled at step kt is the one computed on at
step kt − 1; the barrier is what makes reusing it safe.

### Level 4: 128-bit loads — 29.8 TFLOP/s, 77% of cuBLAS

Code: [`kernel_vectorized`][cu-vectorized], layout [`swizzle`][cu-swizzle].

This level goes back to Level 2's single buffer and changes how the tiles
move: global loads, shared stores and shared reads are all 128-bit
(`float4`). Padding rows by one float would break 16-byte alignment, so an
XOR swizzle spreads rows across banks instead:

```cuda
// W = 4 floats per vector, SLOTS = vectors per row (a power of two).
// The vector slot is XORed with the row; the position inside it is kept,
// so a float4 that starts a slot still starts one.
int swizzle(int row, int col) { return ((col / W) ^ (row & (SLOTS - 1))) * W + col % W; }
```

```
# Level 2's loop, with every tile access a float4
for each k-tile:
    A: float4 loads along k, scattered into As[k][swizzle(k, m)]  (still transposed)
    B: float4 loads along n, stored whole into Bs[k][swizzle(k, n)]
    __syncthreads()
    for k in 0 .. BK-1:
        a[0..7] = 2 float4 reads of As[k] at swizzle(k, tm), swizzle(k, tm + 4)
        b[0..7] = 2 float4 reads of Bs[k] at swizzle(k, tn), swizzle(k, tn + 4)
        64 FMAs, as in Level 2
    __syncthreads()
```

The real win is on the read side. A thread's A and B values now sit in
aligned `float4` slots, so four 128-bit reads replace sixteen 32-bit ones,
and that frees registers:

| 8 × 8 per thread, N = 4096 | Scalar shared reads | 128-bit shared reads |
|---|--:|--:|
| Registers per thread | 255 | **128** |
| Blocks per SM (occupancy) | 1 (17%) | 2 (33%) |
| TFLOP/s | 13.1 | **26.9** |

The sweep then picked 16 × 8 outputs per thread
([sweep][cuda-tiles]): 28.4 TFLOP/s at N = 4096, and **29.8 at N = 8192,
77% of cuBLAS SGEMM** (38.7) and 50% of the FP32 peak. cuBLAS itself gets
65%.

### Tensor Cores

A warp issues `mma.sync.m16n8k16`: a 16 × 16 fp16 tile of A times a
16 × 8 tile of B, accumulated in fp32, 4,096 flops in one instruction,
about 512 flops per SM per cycle. The cost is precision: rounding inputs
to fp16's 10-bit mantissa alone gives errors around 1e-3, and fp16's range
is much smaller.

### Level 5: WMMA — 22.2 TFLOP/s, below the FMA kernels

Code: [`kernel_wmma`][cu-wmma].

Each warp owns one 16 × 16 output tile, converting FP32 to fp16 on the way
into shared memory:

```
# warp: one 16 × 16 tile of C;  block: 2 × 8 warps = a 32 × 128 tile
c = 0                                   # 16 × 16 fp32 accumulator fragment
for each k-tile of 16:
    copy A and B tiles into shared memory, converting fp32 → fp16
    __syncthreads()
    a = load_matrix_sync(As)            # 16 × 16 fp16 fragment
    b = load_matrix_sync(Bs)
    c = mma_sync(a, b, c)               # one 16 × 16 × 16 multiply per barrier pair
    __syncthreads()
store c to C
```

It's slower than Levels 3 and 4. Profiled at 4 × 4
warps, the Tensor pipe is busy only 12% of the time and 88% of
shared-load wavefronts are bank conflicts: `load_matrix_sync` reads 16
rows with a 128-byte pitch, so every row starts in the same bank. One
fragment per warp and one k step per barrier leave nothing to overlap.

### Level 6: raw `ldmatrix` + `mma.sync` — 18.6 TFLOP/s

Code: [`kernel_mma_ldmatrix`][cu-ldmatrix].

Same tiles, one level lower: `ldmatrix` loads straight into the registers
`mma.sync` wants. With 2 × 8 warps it's 16% below Level 5, with 4 × 4 it's
17% above. Either way, 80% of shared loads are still bank conflicts. A
lower-level API doesn't fix a data-layout problem.

### Level 7: pipelined Tensor Cores — 107.9 TFLOP/s

Code: [`kernel_wmma_pipelined`][cu-wmma-pipelined].

This is where the Tensor Cores start to pay, using the structure CUTLASS
is built on:

1. **128 × 128 block tile, k step 32**, so each barrier covers 8× more work.
2. **64 × 32 outputs per warp** (4 × 2 fragments). Each k sub-step issues
   8 MMAs from 6 fragment loads. Register tiling again, at fragment size.
3. **Double buffering with `cp.async`.** It can't convert types, so A and
   B are converted to fp16 in global memory first.
4. **Padded shared memory**: 8 extra halves (16 bytes) per row, the
   smallest pad that keeps everything aligned. It's the fix from
   [part 3](sme2-cache-associativity.md) in a different memory: there one
   extra cache line per row moved B's rows into different cache sets, here
   16 bytes move them into different banks.

```
# block: 128 × 128 tile of C;  warp: 64 × 32 tile = 4 × 2 fragments of 16 × 16
# A and B are already fp16 in global memory
c[4][2] = 0
Level 3's pipeline over k-tiles of 32 (2 buffers, cp.async, rows padded by 8 halves):
    for ks in 0, 16:                                  # two 16-deep steps per k-tile
        b[fn] = load_matrix_sync(Bs[ks][wn + 16·fn])  for fn = 0, 1
        for fm in 0 .. 3:
            a = load_matrix_sync(As[wm + 16·fm][ks])
            c[fm][0] = mma_sync(a, b[0], c[fm][0])    # each b fragment is reused
            c[fm][1] = mma_sync(a, b[1], c[fm][1])    # by all four a fragments
store c to C
```

Padding alone is worth +24% (Nsight kernel time, 32 × 64 warp tiles):

| Level 7 at N = 4096 | Unpadded | Padded |
|---|--:|--:|
| Shared-load bank conflicts | 85% | **1%** |
| Tensor pipe busy | 68% | **86%** |
| TFLOP/s | 80.8 | **100.5** |

Occupancy is 32% (118 registers and 37 KiB of shared memory per block).
With 64 × 32 warp tiles it reaches **107.9 TFLOP/s at N = 8192: 87% of the
Tensor Core peak, 91% of cuBLAS FP16.**

### Level 8: TMA and warp specialisation — 117.6 TFLOP/s

Code: [`kernel_tma`][cu-tma], host side [`launch_tma`][cu-launch-tma] and
[`wave_efficiency`][cu-wave]. Shared with the low-precision formats of
[part 5](lowp-gemm.md).

Level 7's Tensor pipe is 86% busy, but its warps execute 222 million
instructions to issue 34 million MMAs. The rest is address arithmetic and
one `cp.async` per 16 bytes. Hopper and Blackwell (sm_90+) can take that
work off the warps:

- **TMA** (Tensor Memory Accelerator) is a copy engine. The host describes
  the matrix once (`cuTensorMapEncodeTiled`); then one instruction from
  one thread copies a whole 128 × 32 tile into shared memory.
- **Hardware swizzle instead of padding.** TMA permutes the four 16-byte
  chunks of each 64-byte row (chunk c of row r goes to c XOR (r/2 mod 4)),
  so an `ldmatrix` hits eight different bank groups.
- **Warp specialisation.** One producer warp only issues TMA copies; four
  or eight consumer warps only run `ldmatrix` and `mma.sync`. They hand
  off through two `mbarrier`s per stage. No `__syncthreads()` in the loop.
- **64 × 64 warp tiles, deep pipeline.** 32 MMAs per 8 fragment loads.
  Four or six stages fill 96 KiB of shared memory, so one block per SM, at
  10–19% occupancy. The stages in flight hide latency, not other warps.
- **Tile chosen by wave fill.** With one block per SM, blocks run in waves
  of 84. The host picks 128 × 128 over 128 × 256 when that fills the last
  wave more than 5% better: at N = 1024 and 4096
  ([measurements][tuning-l8]).

In pseudocode, the kernel is:

```
# block: one 128 × BN tile of C (BN = 128 or 256), picked in a grouped order
#        so neighbouring blocks share tiles of A and B in L2
# one k-tile = 32 fp16 values of k (64 bytes) for every row of the tile
# per stage s: full[s] completes when TMA has delivered the stage,
#              empty[s] when every consumer warp has finished reading it

producer warp (only lane 0 works):
    for kt in 0 .. k_tiles-1:
        s = kt % STAGES
        if kt >= STAGES:
            wait(empty[s])                       # slot s's previous tile is consumed
        expect(full[s], bytes of A tile + B tile)
        tma_load(A[tile rows,    k-tile kt] -> stage s)   # one instruction per tile;
        tma_load(Bt[tile columns, k-tile kt] -> stage s)  # both complete full[s]

each consumer warp (a 64 × 64 piece of C = 4 × 8 mma tiles of 16 × 8):
    acc = 0
    for kt in 0 .. k_tiles-1:
        s = kt % STAGES
        wait(full[s])
        for each 16-value k step in the stage (two of them):
            4 ldmatrix.x4 for A, 4 for Bt        # addresses XORed per lane (TMA swizzle)
            32 mma.sync.m16n8k16 into acc        # 4 × 8 tiles
        __syncwarp(); lane 0: arrive(empty[s])   # hand slot s back to the producer
    store acc to C
```

Level 8 needs rows contiguous along k, so it takes B transposed (N × K);
the wrapper does that while converting to fp16, which Level 7 does anyway.
cuBLAS runs at the same rate either way (118.8 vs 118.3 TFLOP/s at
N = 8192).

| N = 4096, Nsight Compute | Level 7 (32 × 64 warp tiles) | Level 8 |
|---|--:|--:|
| Time, ms | 1.41 | **1.28** |
| Warp instructions executed | 222 M | **76 M** |
| Tensor pipe busy | 86% | **93%** |
| Shared-load bank conflicts | 1.1% | **0.02%** |
| Occupancy | 32% | 10% |
| Registers per thread | 118 | 186 |

At N = 8192 the Tensor pipe is 99% busy ([profile][profile-l8]). Level 8
reaches **117.6 TFLOP/s at N = 8192 and 120.3 at 16384, 99% of cuBLAS
FP16** in the same run. Below 8192 cuBLAS stays ahead (87% at N = 1024,
93% at 4096), at sizes where Level 8's grid fills only 76–94% of its wave.

### The CUDA ladder

![CUDA GEMM levels at N = 4096 against the measured peaks](assets/cuda-ladder.svg)

| Level | Kernel | N = 1024 | 4096 | 8192 | Occupancy | Registers | Pipe busy | Shared-load conflicts |
|---|---|--:|--:|--:|--:|--:|--:|--:|
| 0 | naive | 3.6 | 3.7 | 3.3 | 100% | 32 | FMA 13% | — |
| 1 | shared-memory tiles | 3.3 | 3.4 | 3.4 | 100% | 40 | FMA 7% | 0% |
| 2 | register tile | 14.9 | 24.3 | 24.9 | 33% | 128 | FMA 50% | 47% |
| 3 | + double buffer | 17.9 | 26.6 | 27.2 | 32% | 128 | FMA 56% | 47% |
| 4 | register tile + 128-bit loads | 16.3 | 28.4 | **29.8** | 33% | 128 | FMA 54% | 40% |
| 5 | WMMA (fp16) | 14.8 | 22.2 | 21.2 | 98% | 40 | Tensor 12% | 88% |
| 6 | `mma.sync` (fp16) | 16.3 | 18.6 | 17.9 | 97% | 40 | Tensor 14% | 80% |
| 7 | pipelined WMMA (fp16) | 63.3 | 104.7 | 107.9 | 32% | 118 | Tensor 86% | 1% |
| 8 | TMA + warp specialisation (fp16) | 72.7 | 106.7 | **117.6** | 10% | 186 | Tensor 93% | 0.02% |

TFLOP/s, median of 3 ([data][cuda-json]). Counters from Nsight Compute at
N = 4096, with Level 2 at BK 16, Level 4 at 8 × 8 per thread, Levels 5–6
at 4 × 4 warps and Level 7 at 32 × 64 warp tiles ([sizes][cuda-tiles]).
Levels 5–6 convert inside the kernel; 7–8 get fp16 inputs.

Occupancy doesn't predict speed: Levels 5–6 fill 97–98% of warp slots and
get 15–17 TFLOP/s; Level 8 fills 10% and gets 107. Against the vendor
library ([`gemm_cuda_cublas*`][cu-gemm]):

| TFLOP/s | N = 4096 | 8192 | 16384 |
|---|--:|--:|--:|
| Level 4, FMA cores | 28.4 | 29.8 | 28.5 |
| cuBLAS SGEMM | 38.2 | 38.7 | 38.9 |
| cuBLAS TF32, Tensor Cores | 56.9 | 60.1 | 60.5 |
| Level 7, FP16 Tensor Cores | 104.7 | 107.9 | 106.0 |
| **Level 8, FP16 Tensor Cores** | **106.7** | **117.6** | **120.3** |
| cuBLAS FP16 | 115.0 | 118.3 | 121.2 |

At N = 256 the register-tiled Levels 2–4 are the *slowest* (0.7–0.9
TFLOP/s against 1.9 for Level 0): a 128 × 128 tile gives 4 blocks for 84
SMs. In FP64 every kernel, cuBLAS included, lands at 0.85–0.97 TFLOP/s,
about 1/64 of FP32 on consumer Blackwell, and the ladder doesn't apply.

---

## Part II: Metal on the M4 Max GPU

The Metal kernels follow the same plan with fewer rungs, because there's
no Tensor Core path to unlock. All six live in one file,
[`gemm.metal`][m-src], compiled at run time from source; the host side is
[`gemm_metal.mm`][m-host] and the level list is in [`metal.hpp`][m-hpp].
Levels 2–5 need tile-multiple shapes and fall back to Level 1 otherwise
([`effective`][m-effective]).

One Metal-specific trap first. The Metal compiler leaves fixed-trip loops
over per-thread arrays rolled, which means the accumulators get indexed
at run time and spill to memory. The 32 × 32 simdgroup kernels then run at
1.2–2.0 TFLOP/s. Every tile loop in the file is marked
[`HPC_UNROLL`][m-unroll] (`clang loop unroll(full)`); without it the tile
sweep is meaningless ([details][metal-unroll]).

### Level 0: one thread per output — 1.2 TFLOP/s

Code: [`gemm_naive`][m-naive]. The same loop as CUDA Level 0, with `fma()`.
It reaches 8% of peak at N = 4096 and drops to 0.9 TFLOP/s at 8192.

### Level 1: threadgroup tiles — 2.4 TFLOP/s, faster this time

Code: [`gemm_tiled`][m-tiled].

The exact counterpart of CUDA Level 1: 32 × 32 tiles in threadgroup
memory, one output per thread. Here it gives **1.6–2.7×** over Level 0
instead of a slowdown. It isn't the cache: Level 0's device loads already
hit L1 89% of the time. Both levels run at ~95% occupancy and are limited
by instruction issue, and Level 1 gets twice the FP32 work through it
(F32 units busy 15% vs 8%), so a threadgroup load costs fewer issue slots
than a device load here. 32 × 32 beats 16 × 16 by 4–15%
([sweep][metal-tiles]). This level also handles any shape, so it's the
fallback for the others.

### Level 2: register tiling — 7.6 TFLOP/s

Code: [`gemm_reg_tile`][m-reg-tile].

Same idea as CUDA Level 2: a 64 × 64 tile per threadgroup, **8 × 4
outputs per thread**, A stored transposed in threadgroup memory so both
operand reads are contiguous, and `float4` loads and stores:

```
for each k0 step of 16:
    cooperatively load A (64×16, transposed) and B (16×64) into threadgroup memory
    barrier
    for k in 0..16:
        a[0..8] = As[k][my rows];  b[0..4] = Bs[k][my cols]
        acc[i][j] = fma(a[i], b[j], acc[i][j])   # 32 FMAs from 12 reads
    barrier
write acc to C with float4 stores
```

**3.0× over Level 1** at N = 2048, the largest single step on this GPU
too. The interesting part is the tile choice: 8 × 8 per thread, which was
right on the RTX, is 14–31% *slower* here than 8 × 4. The counters point
at registers: 8 × 8 fills more of the register file (34% vs 25% of L1)
and runs at lower occupancy (21% vs 27%), and its F32 units are busy 40%
of the time against 47% for 8 × 4. 4 × 4 has the opposite problem: higher
occupancy (31%) but more loads per FMA ([sweep][metal-tiles]).

### Level 3: simdgroup matrices — 12.7 TFLOP/s

Code: [`gemm_simd`][m-simd], inner step [`simd_mma`][m-simd-mma].

Each simdgroup owns a 32 × 32 block of C as 4 × 4 `simdgroup_float8x8`
accumulators, and loads its A and B fragments **straight from device
memory**, with no threadgroup stage at all. Four simdgroups (2 × 2) make a
64 × 64 tile. The inner step is the register tile at fragment size:

```
# one 8-deep k step: FM fragments of A, FN of B, FM × FN multiply-adds
for i < FM: simdgroup_load(fa[i], a + i*8*lda, lda)
for j < FN: simdgroup_load(fb[j], b + j*8, ldb)
for i < FM, j < FN: simdgroup_multiply_accumulate(acc[i][j], fa[i], fb[j], acc[i][j])
```

That's **1.7× Level 2** and 85% of the FP32 peak at N = 2048, even though the same
ALUs do the arithmetic. Each element of a fragment load feeds eight
multiply-adds instead of one, so far fewer instructions go to moving
operands: the F32 units are busy 80% of the time, against 47% in Level 2. It's the Metal analogue of what Level 8 did on NVIDIA: same
math, less overhead around it.

### Level 4: threadgroup staging — 12.2 TFLOP/s, mostly slower

Code: [`gemm_simd_tg`][m-simd-tg], tile copy [`load_tile`][m-load-tile].

The obvious next step from the CUDA playbook: stage 64 × 16 and 16 × 64
tiles of A and B in threadgroup memory, so each element comes from device
memory once per threadgroup instead of once per simdgroup. Rows are
padded by 16 bytes, the same pad as CUDA Level 7.

```
for each k0 step of 16:
    load_tile(A block -> As, padded rows); load_tile(B block -> Bs, padded rows)
    barrier
    for kk in 0, 8: simd_mma(acc, &As[my rows][kk], &Bs[kk][my cols])
    barrier
```

From N = 1024 to 4096 this is **2–10% slower** than Level 3: the GPU's
caches were already serving the reuse between simdgroups (Level 3's
device loads hit L1 60% of the time), and the extra copy and barriers cost
more than they save. It wins only at N = 8192, **11.6 against 6.2
TFLOP/s**. There Level 3's L1 hit rate drops to 48%, its DRAM reads rise
from 226 to 396 GB/s and its F32 units fall from 80% to 42% busy, while
Level 4 stays at 72%. So this level is insurance for large matrices, not
a speed-up.

### Level 5: fp16 inputs — 13.7 TFLOP/s

Code: the same [`gemm_simd_tg`][m-simd-tg] instantiated with `half`
inputs (`gemm_simd_tg_f16`); accumulation stays in FP32.

Since fp16 runs at the FP32 rate on this GPU, this can only help by
moving half the bytes. It does: **8–17% over Level 4** from N = 2048, and
100–104% of MPS's FP32 path. Compare that with the RTX, where fp16 doubles
the peak.

### The Metal ladder

![Metal GEMM levels at N = 4096 against the measured peak](assets/metal-ladder.svg)

| Level | Kernel | N = 256 | 1024 | 2048 | 4096 | 8192 | Occupancy | F32 busy | L1 hit rate |
|--:|---|--:|--:|--:|--:|--:|--:|--:|--:|
| 0 | naive | 0.96 | 1.34 | 1.35 | 1.24 | 0.87 | 99% | 8% | 89% |
| 1 | threadgroup tiles (32 × 32) | 1.51 | 2.38 | 2.43 | 2.42 | 2.36 | 94% | 15% | 1% |
| 2 | register tile (8 × 4 per thread) | 1.24 | 6.37 | 7.35 | 7.56 | 7.62 | 27% | 47% | 2% |
| 3 | simdgroup matrices | 2.07 | **10.98** | **12.65** | **12.74** | 6.22 | 26% | 80% | 60% |
| 4 | + threadgroup staging | 1.50 | 9.89 | 12.36 | 12.22 | **11.57** | 26% | 75% | 4% |
| 5 | + fp16 inputs | 1.63 | 10.73 | 13.37 | 13.66 | 13.56 | 26% | 84% | 31% |
| ref | MPS, FP32 | 3.57 | 12.39 | 13.40 | 13.51 | 12.99 | 28% | 84% | 66% |
| ref | MPS, fp16 inputs | 5.13 | 13.91 | 14.76 | 14.72 | 14.58 | | | |

TFLOP/s, median of three sessions ([report][metal-report],
[benchmarks.md][bench-metal-md]). Best FP32 kernel per column in bold.
Counters at N = 4096 from Instruments ([data][metal-counters]): kernel
occupancy, the time the F32 units are busy (of 40 × 128 lanes at 1578
MHz, so it tracks TFLOP/s ÷ 16.2), and the L1 hit rate of device-memory
loads; loads from threadgroup memory don't go through it. The tile sweep behind each default is in
[metal.md][metal-tiles].

Against MPS, the best FP32 kernel reaches 94%, 94% and 89% at N = 2048,
4096 and 8192. MPS with fp16 inputs is the fastest row, 14.8 TFLOP/s, 99%
of the peak. At N = 256 MPS is 1.7–3.7× faster than anything here: a
64 × 64 tile gives 16 threadgroups for 40 cores.

---

## What carried over, and what didn't

| | RTX 5080 (CUDA) | M4 Max GPU (Metal) |
|---|---|---|
| Biggest SIMT step | register tile, 6.6× | register tile, 3.0× |
| Scratchpad tiles without register reuse | 9% slower | 1.8× faster |
| Matrix-unit path, naive | slower than FMA kernels | 1.7× faster than FMA kernels |
| Staging matrix operands in the scratchpad | essential (Level 7) | slower until N = 8192 |
| Padding / swizzle on the scratchpad | +24% (measured ablation) | used, not ablated |
| fp16 inputs | 2× peak, needs a new kernel structure | +8–17%, bytes only |
| Best FP32 kernel, % of peak | 50% (29.8 / 59.7) | 86% (12.7 / 14.9) |
| Best kernel vs vendor | 99% of cuBLAS FP16 | 94% of MPS FP32 |

The register tile is the one idea that paid off everywhere, on both GPUs
and on the CPUs before them. Everything about the scratchpad is
GPU-specific: NVIDIA's L1 made explicit tiling pointless until the
Tensor Cores needed a conflict-free layout, while Apple's GPU wanted the
tiles early and the matrix-operand stage only once the cache gave out.

The matrix API helped on both, for different reasons. On the RTX it
unlocks twice the arithmetic, but only once every load around it is
fixed. On the M4 the arithmetic is the same, and the gain comes entirely
from issuing fewer operand instructions.

## Correctness

Every kernel is checked element by element against a CPU reference, with
inputs uniform in [−1, 1]
([`test_gemm_cuda.cpp`][test-cuda], [`test_gemm_metal.cpp`][test-metal]).
An element passes if its relative error (denominator clamped to ≥ 1) is
below 1e-4 for FP32 and 1e-2 for fp16 / TF32, or its absolute error is
below 1e-3 (FP32) or 1e-2 (fp16). CUDA FP64 uses 1e-10 / 1e-9.

Shapes include squares from 17 to 512 and partial tiles in every
dimension (17 × 33 × 65, 129 × 37 × 131, …). CUDA Level 8 also runs K = 544
(twice around its stage ring) and an exact 84-block grid. Metal adds empty
products, runs every tile variant, checks that off-tile shapes fall back
to Level 1, and runs each GEMM twice into the same C to catch kernels that
accumulate instead of overwrite.

## Limitations

- **One GPU of each kind.** RTX 5080 with CUDA 13.2 / 13.4, driver 615.71,
  clock 2.83–2.90 GHz. M4 Max 40-core GPU, macOS 26.3.1. Other boards and
  chips will differ.
- **The Metal numbers are for High Power mode on AC.** Other power
  states give lower rates.
- **fp16 levels aren't FP32 GEMMs.** They round inputs to a 10-bit
  mantissa; compare them with each other and with the vendor fp16 rows.
- **No autotuning.** Tiles come from one sweep per GPU
  ([cuda.md][cuda-tiles], [metal.md][metal-tiles]) and favour large square
  matrices. The raw device entry points of CUDA Levels 7–8 and Metal
  Levels 2–5 need tile multiples.
- **The CUDA FP64 microbenchmark reads low** (0.82 against 0.96 TFLOP/s for
  the FP64 GEMMs); its loop compiles with padding between dependent FMAs.

## Takeaways

1. **Measure the roof first.** 59.7 / 124.4 TFLOP/s on the RTX and 14.9 on
   the M4 make every later number a percentage of something real.
2. **Register reuse first, everything else second.** It was the biggest
   step on both GPUs. Moving loads into the scratchpad without it gained
   nothing on NVIDIA.
3. **Don't assume a technique transfers.** Threadgroup tiles helped Metal
   where shared-memory tiles didn't help CUDA; staging matrix operands was
   essential on CUDA and a loss on Metal below N = 8192. Measure each one.
4. **Count loads per useful operation, then count conflicts.** 128-bit
   reads doubled CUDA Level 4 by freeing registers; 16 bytes of padding
   made Level 7 24% faster.
5. **The last mile is overhead, not arithmetic.** CUDA Level 8 uses the
   same MMA as Level 7 and gets 99% of cuBLAS by moving the copies to TMA
   and a producer warp. Metal Level 3 gets 1.7× from the same ALUs by
   spending fewer instructions on operands.

**Next:** [part 5](lowp-gemm.md) multiplies in bf16, fp16, INT8 and FP8,
on the RTX 5080 and on the CPUs, and measures what each format gains in
speed and costs in accuracy.

## Reproduce

```bash
git clone https://github.com/vdeviatkov/hpc-math-core && cd hpc-math-core
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build              # every CUDA or Metal level the machine supports

# NVIDIA
./build/benchmarks/cuda_peak        # peaks and bandwidth
./build/benchmarks/bench_gemm_cuda  # every level, every size
# The published run uses -DCMAKE_CUDA_ARCHITECTURES=120a; the fp16 path is the
# same in a plain sm_120 build (the 'a' target matters only for part 5's FP8).
ncu --clock-control none -k regex:kernel_vectorized --launch-skip 1 --launch-count 1 \
    ./build/benchmarks/bench_gemm_cuda --benchmark_filter='CudaVectorized/f32/N=4096'

# Apple
sudo pmset -c powermode 2 && sudo -v                          # High Power mode, powermetrics
python3 benchmarks/scripts/metal_session.py run                 # 3 sessions, clock-logged, ~35 min
python3 benchmarks/scripts/metal_session.py counters            # Instruments GPU counters per level
```

Kernels, in level order: [`src/cuda/gemm_kernels.cuh`][cu-kernels-main]
(host side [`gemm.cu`][cu-gemm]) and [`src/metal/gemm.metal`][m-src-main]
(host side [`gemm_metal.mm`][m-host]). Raw data, profiles and method:
[experiments/cuda-machine][cuda-data] and [experiments/metal-m4][metal-data].

<!-- CUDA code, pinned to the commit the article was measured with -->
[cu-naive]: https://github.com/vdeviatkov/hpc-math-core/blob/c0e9ac67e53a21632f342b3bcdb2dd319901c296/src/cuda/gemm_kernels.cuh#L335-L346
[cu-blocked]: https://github.com/vdeviatkov/hpc-math-core/blob/c0e9ac67e53a21632f342b3bcdb2dd319901c296/src/cuda/gemm_kernels.cuh#L361-L382
[cu-reg-tile]: https://github.com/vdeviatkov/hpc-math-core/blob/c0e9ac67e53a21632f342b3bcdb2dd319901c296/src/cuda/gemm_kernels.cuh#L457-L478
[cu-tile-fma]: https://github.com/vdeviatkov/hpc-math-core/blob/c0e9ac67e53a21632f342b3bcdb2dd319901c296/src/cuda/gemm_kernels.cuh#L413-L427
[cu-fma-outer]: https://github.com/vdeviatkov/hpc-math-core/blob/c0e9ac67e53a21632f342b3bcdb2dd319901c296/src/cuda/gemm_kernels.cuh#L402-L409
[cu-double-buf]: https://github.com/vdeviatkov/hpc-math-core/blob/c0e9ac67e53a21632f342b3bcdb2dd319901c296/src/cuda/gemm_kernels.cuh#L497-L520
[cu-pipeline]: https://github.com/vdeviatkov/hpc-math-core/blob/c0e9ac67e53a21632f342b3bcdb2dd319901c296/src/cuda/gemm_kernels.cuh#L193-L211
[cu-vectorized]: https://github.com/vdeviatkov/hpc-math-core/blob/c0e9ac67e53a21632f342b3bcdb2dd319901c296/src/cuda/gemm_kernels.cuh#L571-L631
[cu-swizzle]: https://github.com/vdeviatkov/hpc-math-core/blob/c0e9ac67e53a21632f342b3bcdb2dd319901c296/src/cuda/gemm_kernels.cuh#L555-L558
[cu-wmma]: https://github.com/vdeviatkov/hpc-math-core/blob/c0e9ac67e53a21632f342b3bcdb2dd319901c296/src/cuda/gemm_kernels.cuh#L741-L803
[cu-ldmatrix]: https://github.com/vdeviatkov/hpc-math-core/blob/c0e9ac67e53a21632f342b3bcdb2dd319901c296/src/cuda/gemm_kernels.cuh#L877-L930
[cu-wmma-pipelined]: https://github.com/vdeviatkov/hpc-math-core/blob/c0e9ac67e53a21632f342b3bcdb2dd319901c296/src/cuda/gemm_kernels.cuh#L995-L1052
[cu-tma]: https://github.com/vdeviatkov/hpc-math-core/blob/c0e9ac67e53a21632f342b3bcdb2dd319901c296/src/cuda/gemm_kernels.cuh#L1253-L1314
[cu-launch-tma]: https://github.com/vdeviatkov/hpc-math-core/blob/c0e9ac67e53a21632f342b3bcdb2dd319901c296/src/cuda/gemm_kernels.cuh#L1457-L1471
[cu-wave]: https://github.com/vdeviatkov/hpc-math-core/blob/c0e9ac67e53a21632f342b3bcdb2dd319901c296/src/cuda/gemm_kernels.cuh#L1448-L1451
[cu-time]: https://github.com/vdeviatkov/hpc-math-core/blob/c0e9ac67e53a21632f342b3bcdb2dd319901c296/src/cuda/gemm.cu#L255-L271
[cu-gemm]: https://github.com/vdeviatkov/hpc-math-core/blob/main/src/cuda/gemm.cu
[cu-kernels-main]: https://github.com/vdeviatkov/hpc-math-core/blob/main/src/cuda/gemm_kernels.cuh
[cuda-peak]: https://github.com/vdeviatkov/hpc-math-core/blob/main/benchmarks/experiments/cuda_peak.cu
[bench-cuda]: https://github.com/vdeviatkov/hpc-math-core/blob/main/benchmarks/bench_gemm_cuda.cpp
[test-cuda]: https://github.com/vdeviatkov/hpc-math-core/blob/main/tests/test_gemm_cuda.cpp
[cuda-tiles]: https://github.com/vdeviatkov/hpc-math-core/blob/main/docs/kernels/cuda.md
[cuda-json]: https://github.com/vdeviatkov/hpc-math-core/blob/main/docs/experiments/cuda-machine/bench_gemm_cuda.json
[cuda-data]: https://github.com/vdeviatkov/hpc-math-core/tree/main/docs/experiments/cuda-machine
[profile-l8]: https://github.com/vdeviatkov/hpc-math-core/blob/main/docs/experiments/cuda-machine/profile_level8_N8192.csv
[tuning-l8]: https://github.com/vdeviatkov/hpc-math-core/blob/main/docs/experiments/lowp/tuning_level8.csv

<!-- Metal code, pinned to the commit the article was written against -->
[m-unroll]: https://github.com/vdeviatkov/hpc-math-core/blob/35f381e51b449704bb5c9013095e931f7b397836/src/metal/gemm.metal#L23-L25
[m-load-tile]: https://github.com/vdeviatkov/hpc-math-core/blob/35f381e51b449704bb5c9013095e931f7b397836/src/metal/gemm.metal#L47-L58
[m-simd-mma]: https://github.com/vdeviatkov/hpc-math-core/blob/35f381e51b449704bb5c9013095e931f7b397836/src/metal/gemm.metal#L70-L88
[m-naive]: https://github.com/vdeviatkov/hpc-math-core/blob/35f381e51b449704bb5c9013095e931f7b397836/src/metal/gemm.metal#L104-L114
[m-tiled]: https://github.com/vdeviatkov/hpc-math-core/blob/35f381e51b449704bb5c9013095e931f7b397836/src/metal/gemm.metal#L124-L145
[m-reg-tile]: https://github.com/vdeviatkov/hpc-math-core/blob/35f381e51b449704bb5c9013095e931f7b397836/src/metal/gemm.metal#L162-L212
[m-simd]: https://github.com/vdeviatkov/hpc-math-core/blob/35f381e51b449704bb5c9013095e931f7b397836/src/metal/gemm.metal#L231-L245
[m-simd-tg]: https://github.com/vdeviatkov/hpc-math-core/blob/35f381e51b449704bb5c9013095e931f7b397836/src/metal/gemm.metal#L272-L303
[m-fma-peak]: https://github.com/vdeviatkov/hpc-math-core/blob/35f381e51b449704bb5c9013095e931f7b397836/src/metal/gemm.metal#L326-L345
[m-gpu-seconds]: https://github.com/vdeviatkov/hpc-math-core/blob/35f381e51b449704bb5c9013095e931f7b397836/src/metal/gemm_metal.mm#L152-L159
[m-effective]: https://github.com/vdeviatkov/hpc-math-core/blob/35f381e51b449704bb5c9013095e931f7b397836/src/metal/gemm_metal.mm#L318-L323
[m-src]: https://github.com/vdeviatkov/hpc-math-core/blob/35f381e51b449704bb5c9013095e931f7b397836/src/metal/gemm.metal
[m-src-main]: https://github.com/vdeviatkov/hpc-math-core/blob/main/src/metal/gemm.metal
[m-host]: https://github.com/vdeviatkov/hpc-math-core/blob/main/src/metal/gemm_metal.mm
[m-hpp]: https://github.com/vdeviatkov/hpc-math-core/blob/main/src/gemm/metal.hpp
[bench-metal]: https://github.com/vdeviatkov/hpc-math-core/blob/main/benchmarks/bench_gemm_metal.cpp
[test-metal]: https://github.com/vdeviatkov/hpc-math-core/blob/main/tests/test_gemm_metal.cpp
[metal-tiles]: https://github.com/vdeviatkov/hpc-math-core/blob/main/docs/kernels/metal.md
[metal-report]: https://github.com/vdeviatkov/hpc-math-core/blob/main/docs/experiments/metal-m4/session-2026-12-01/report.md
[metal-clock]: https://github.com/vdeviatkov/hpc-math-core/blob/main/docs/experiments/metal-m4/README.md#clock-and-power
[m-session]: https://github.com/vdeviatkov/hpc-math-core/blob/main/benchmarks/scripts/metal_session.py
[metal-counters]: https://github.com/vdeviatkov/hpc-math-core/blob/main/docs/experiments/metal-m4/counters-2026-12-01/counters.md
[metal-data]: https://github.com/vdeviatkov/hpc-math-core/tree/main/docs/experiments/metal-m4
[metal-unroll]: https://github.com/vdeviatkov/hpc-math-core/blob/main/docs/experiments/metal-m4/README.md#unrolling
[bench-metal-md]: https://github.com/vdeviatkov/hpc-math-core/blob/main/docs/benchmarks.md#apple-m4-max-gpu--metal
