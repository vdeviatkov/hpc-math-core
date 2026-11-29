---
title: "Matrix Multiplication on an RTX 5080: Nine CUDA Kernels from 3.7 to 120 TFLOP/s"
description: "Nine CUDA matrix-multiplication kernels on an RTX 5080, from 3.7 to 120 TFLOP/s, with measured limits, hardware counters and cuBLAS comparisons."
date: 2026-10-15
series_part: 4
permalink: /articles/cuda-gemm.html
---
# Matrix multiplication on an RTX 5080: nine CUDA kernels from 3.7 to 120 TFLOP/s

*Measured on an NVIDIA GeForce RTX 5080 (Blackwell, sm_120). The code is in
[hpc-math-core](https://github.com/vdeviatkov/hpc-math-core).*

> **Matrix multiplication, from SIMD to Tensor Cores** · 1. [SIMD on CPU cores](simd-gemm.md) · 2. [The SME2 matrix unit](sme2-gemm.md) · 3. [Cache-set conflicts](sme2-cache-associativity.md) · **4. CUDA on an RTX 5080** (this article) · 5. [Low-precision formats](lowp-gemm.md)

The CPU articles reached about 1.6 TFLOP/s with one thread driving Apple's
matrix unit. The RTX 5080 has 84 streaming multiprocessors (SMs), each with
128 FP32 lanes and four Tensor Cores. Making use of that hardware requires
careful data reuse and scheduling.

This article develops nine CUDA matrix-multiplication kernels, including
two changes that reduce performance. The first five use FP32 arithmetic;
the remaining four use fp16 inputs with FP32 accumulation.

**Key results**

- Measured limits: **59.7 TFLOP/s FP32**, **124.4 TFLOP/s on the FP16
  Tensor Cores** and **812 GB/s** of DRAM bandwidth. At N = 4096 a GEMM is
  limited by on-chip reuse, not by DRAM.
- On the FMA cores, register tiling is the biggest single step, **3.7 →
  24.3 TFLOP/s**. The best FMA kernel reaches **29.8 TFLOP/s, 77% of
  NVIDIA cuBLAS SGEMM**.
- Tensor Cores alone don't help: the WMMA kernel runs at 22.2 TFLOP/s,
  below the FMA kernels, held back by shared-memory bank conflicts.
  Pipelining with padded shared memory reaches **107.9 TFLOP/s**.
- The last step is about moving data: TMA loads and a dedicated loader warp
  give **117–120 TFLOP/s at N ≥ 8192, 99% of cuBLAS FP16**.

## The machine, measured

A GPU runs threads in groups of 32 called *warps*. An SM keeps up to 48
warps resident, and every cycle each of its four schedulers issues an
instruction from a warp that is ready to run. While one warp waits for
memory, another one runs. How many warps fit on an SM at once, its
*occupancy*, depends on how many registers and how much shared memory each
thread block uses.

| RTX 5080 | |
|---|--:|
| SMs | 84 |
| FP32 lanes per SM | 128 |
| Tensor Cores per SM | 4 |
| Resident threads (warps) per SM | 1,536 (48) |
| Registers per SM | 65,536 × 32 bit |
| Shared memory per SM | 100 KiB |
| L2 cache, whole GPU | 64 MiB |
| DRAM | 16 GB, 256-bit bus |

For example, a block of 256 threads using 128 registers each needs 32,768
registers. Two such blocks fit on an SM, so 16 of the 48 warp slots are
filled: 33% occupancy. This calculation comes back in several of the steps
below.

The peaks come from small kernels that do nothing else
([`cuda_peak`](https://github.com/vdeviatkov/hpc-math-core/blob/main/benchmarks/experiments/cuda_peak.cu)):
FMA chains on registers, `mma.sync` on registers, and a 1 GiB copy. The SM
clock depends on power draw. Under the FP32 FMA load the board draws 300 W
and runs at 2.83 GHz; under the other loads it runs at 2.89–2.90 GHz.

| | Measured | Implied per SM per cycle |
|---|--:|--:|
| FP32 FMA | **59.7 TFLOP/s** | 251 flops: 98% of 128 lanes × 2 |
| FP64 FMA | 0.82 TFLOP/s (GEMM kernels reach 0.96) | ~2 lanes |
| FP16 Tensor Cores, fp32 accumulate | **124.4 TFLOP/s** | 513 flops (≈ 512) |
| DRAM, copy | **812 GB/s** | |

From these, a kernel needs **74 flops per byte** of DRAM traffic
(59.7 / 0.812) to be compute-bound on the FMA cores, and **153** on the
Tensor Cores. A 4096 × 4096 FP32 GEMM does 137 Gflop on 192 MiB of data,
which is 683 flops per byte if each element crosses DRAM only once. So
DRAM bandwidth isn't the limit at this size. What matters is how often each
element is read again from L2 and from shared memory.

### How the kernels are timed

Timings measure GPU execution. A, B and C are allocated and filled on the
GPU before an untimed warm-up call; CUDA events then measure the timed
launch. PCIe transfers are excluded. At N = 4096 those transfers take
about 12 ms, several times longer than the GEMM, so these results apply to
workloads whose data is already on the GPU
([`gemm_cuda_time_ms`](https://github.com/vdeviatkov/hpc-math-core/blob/c0e9ac67e53a21632f342b3bcdb2dd319901c296/src/cuda/gemm.cu#L255-L271),
[`bench_gemm_cuda.cpp`](https://github.com/vdeviatkov/hpc-math-core/blob/main/benchmarks/bench_gemm_cuda.cpp)).

Throughput is measured with CUDA 13.4, at each level's best tile sizes from
a sweep. Hardware counters come from Nsight Compute with CUDA 13.2, at
N = 4096 and the GPU's normal clock (`--clock-control none`). Some levels
were profiled with other tile sizes; the sections say which, and so does
[the ladder table](#the-ladder-measured).

## Level 0: one thread per output — 3.7 TFLOP/s

Code: [`kernel_naive`](https://github.com/vdeviatkov/hpc-math-core/blob/c0e9ac67e53a21632f342b3bcdb2dd319901c296/src/cuda/gemm_kernels.cuh#L335-L346).

```cuda
template <typename T>
__global__ void kernel_naive(const T* __restrict__ A, const T* __restrict__ B, T* __restrict__ C,
                             int M, int K, int N) {
    const int i = blockIdx.y * blockDim.y + threadIdx.y;
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= M || j >= N)
        return;
    T acc = T{0};
    for (int k = 0; k < K; ++k)
        acc += A[i * K + k] * B[k * N + j];
    C[i * N + j] = acc;
}
```

With a 16 × 16 thread block, one warp covers two rows of 16 threads. Both
halves load the same 16 contiguous elements of B, and each broadcasts its
own A(i,k). Of the bytes in the 32-byte sectors these loads touch, 56% are
used: all of B's, but only 12.5% of A's. The caches provide substantial reuse, with L1
hitting 87% of sectors and L2 94% of the rest. The limit is the instruction
count. Every FMA needs two loads, and the FMA pipe is busy only 13% of the
time.

## Level 1: shared-memory tiles — 3.4 TFLOP/s, slower

Code: [`kernel_blocked`](https://github.com/vdeviatkov/hpc-math-core/blob/c0e9ac67e53a21632f342b3bcdb2dd319901c296/src/cuda/gemm_kernels.cuh#L361-L382).

Each 16 × 16 block copies 16 × 16 tiles of A and B into shared memory and
computes from there, which cuts global loads by 16×. At N = 4096 it runs
9% *slower*.

The counters explain it. The kernel still issues two loads per FMA, now
from shared memory (4.3 billion shared-load wavefronts for 2.1 billion warp
FMAs), and it adds two `__syncthreads()` per 16 FMAs. Level 0's loads were
already hitting L1, so moving them to shared memory saved nothing. Reuse
has to happen in registers.

## Level 2: register tiling — 24.3 TFLOP/s

Code: [`kernel_reg_tile`](https://github.com/vdeviatkov/hpc-math-core/blob/c0e9ac67e53a21632f342b3bcdb2dd319901c296/src/cuda/gemm_kernels.cuh#L457-L478).

Each thread now computes an 8 × 8 block of C, held in 64 registers. A block
of 256 threads covers 128 × 128 outputs and stages 128 × 32 tiles of A and
32 × 128 tiles of B in shared memory. At each k step a thread reads 8 values
of A and 8 of B and multiplies every pair, 64 FMAs. The inner loop is
[`tile_fma`](https://github.com/vdeviatkov/hpc-math-core/blob/c0e9ac67e53a21632f342b3bcdb2dd319901c296/src/cuda/gemm_kernels.cuh#L413-L427) with
[`fma_outer`](https://github.com/vdeviatkov/hpc-math-core/blob/c0e9ac67e53a21632f342b3bcdb2dd319901c296/src/cuda/gemm_kernels.cuh#L402-L409), here with TM = TN = 8 and BK = 32:

```cuda
template <typename T, int TM, int TN>
__device__ __forceinline__ void fma_outer(T (&c)[TM][TN], const T (&a)[TM], const T (&b)[TN]) {
    #pragma unroll
    for (int m = 0; m < TM; ++m)
        #pragma unroll
        for (int n = 0; n < TN; ++n)
            c[m][n] += a[m] * b[n];          // TM × TN FMAs from TM + TN loads
}

/// Accumulate one shared-memory k-tile into the register tile at (tm, tn)
/// of the block tile. As is transposed (As[k][m]), Bs natural (Bs[k][n]).
template <typename T, int BK, int TM, int TN, int LDA, int LDB>
__device__ __forceinline__ void tile_fma(T (&acc)[TM][TN], const T (&As)[BK][LDA], const T (&Bs)[BK][LDB],
                                         int tm, int tn) {
    #pragma unroll
    for (int k = 0; k < BK; ++k) {
        T a[TM], b[TN];
        #pragma unroll
        for (int m = 0; m < TM; ++m)
            a[m] = As[k][tm + m];
        #pragma unroll
        for (int n = 0; n < TN; ++n)
            b[n] = Bs[k][tn + n];
        fma_outer(acc, a, b);
    }
}
```

This is the micro-kernel of the CPU
articles, written for one thread. Each
shared-memory load now feeds four FMAs instead of half of one, and a block
does 32 flops per byte of A and B it loads. The result is **6.6× Level 0**,
the biggest single step in the ladder.

Three things still hold it back (profiled with 16-step tiles, BK 16, which
is 3% slower than the BK 32 kernel):

- 128 registers per thread leave room for two blocks per SM: **33%
  occupancy**.
- The FMA pipe is busy **50%** of the time.
- **47%** of shared-memory load wavefronts are bank conflicts. The 16
  threads of a half-warp read `Bs[k][tn + n]` with `tn` 8 floats apart, so
  lanes four apart land in the same one of the 32 banks.

How the tiles are loaded matters as much as the arithmetic. If consecutive
threads load consecutive *rows* of the A tile, a warp's 32 loads hit 32
different lines of A. Having consecutive threads load consecutive elements
of a row instead, so the loads coalesce, and transposing when storing to
shared memory, makes this level 27% faster and the next one 36%.

## Level 3: double buffering — 26.6 TFLOP/s

Code: [`kernel_double_buf`](https://github.com/vdeviatkov/hpc-math-core/blob/c0e9ac67e53a21632f342b3bcdb2dd319901c296/src/cuda/gemm_kernels.cuh#L497-L520).

Two shared-memory buffers take turns: the block computes on tile k while
tile k + 1 is being copied in. On sm_80 and later the copy uses `cp.async`,
which moves data from global to shared memory without passing through
registers and without stalling the thread, so the copy overlaps with the
FMAs. This improves throughput by **9%**.

The double buffering is one helper,
[`cp_async_pipeline`](https://github.com/vdeviatkov/hpc-math-core/blob/c0e9ac67e53a21632f342b3bcdb2dd319901c296/src/cuda/gemm_kernels.cuh#L193-L211), shared with the later kernels;
`load` issues the copies of a tile and `compute` runs the register tile on
one buffer:

```cuda
template <int STAGES, typename Load, typename Compute>
__device__ __forceinline__ void cp_async_pipeline(int k_tiles, Load load, Compute compute) {
    #pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {   // fill the pipeline
        if (s < k_tiles)
            load(s, s);
        cp_async_commit();
    }
    for (int kt = 0; kt < k_tiles; ++kt) {
        cp_async_wait<STAGES - 2>();  // this thread's copies of tile kt have landed
        __syncthreads();              // ... every thread's, and nobody still reads tile kt - 1
        const int next = kt + STAGES - 1;
        if (next < k_tiles)
            load(next, next % STAGES);
        cp_async_commit();  // possibly empty: keeps the group count uniform
        compute(kt % STAGES);
    }
    cp_async_wait<0>();
}
```

## Level 4: 128-bit loads — 29.8 TFLOP/s, 77% of cuBLAS

Code: [`kernel_vectorized`](https://github.com/vdeviatkov/hpc-math-core/blob/c0e9ac67e53a21632f342b3bcdb2dd319901c296/src/cuda/gemm_kernels.cuh#L571-L631).

This level loads the A and B tiles with `float4`, four elements per
instruction. An XOR swizzle of the shared-memory layout replaces the +1
padding, which would break 16-byte alignment
([`swizzle`](https://github.com/vdeviatkov/hpc-math-core/blob/c0e9ac67e53a21632f342b3bcdb2dd319901c296/src/cuda/gemm_kernels.cuh#L555-L558)): the vector slot is XORed with the row,
so a column that starts a slot still starts one.

```cuda
template <int W, int SLOTS>   // W elements per vector, SLOTS vectors per row (a power of two)
__device__ __forceinline__ int swizzle(int row, int col) {
    return ((col / W) ^ (row & (SLOTS - 1))) * W + col % W;
}
```

The bigger change is on the read side. A thread's values of A and B now sit in aligned `float4` slots,
so it can read them with 128-bit loads. With 8 × 8 outputs per thread,
four 128-bit loads replace sixteen 32-bit ones:

| `gemm_cuda_vectorized`, 8 × 8 per thread, N = 4096 | Scalar shared reads | 128-bit shared reads |
|---|--:|--:|
| Registers per thread | 255 | **128** |
| Blocks per SM (occupancy) | 1 (17%) | 2 (33%) |
| TFLOP/s | 13.1 | **26.9** |

With scalar reads the kernel needs 255 registers, so only one block fits
per SM. The vector reads free half of them. Bank conflicts fall to 40% of
wavefronts and the FMA pipe is busy 54% of the time. The sweep picked
16 × 8 outputs per thread, which gets more FMAs out of each shared-memory
read: 28.4 TFLOP/s at N = 4096 against 26.8 with 8 × 8
([sweep](https://github.com/vdeviatkov/hpc-math-core/blob/main/docs/kernels/cuda.md)).
At N = 8192 it reaches **29.8 TFLOP/s, 77% of cuBLAS SGEMM** (38.7 TFLOP/s)
and 50% of the FP32 peak. cuBLAS itself reaches 65% of that peak.

## Tensor Cores

A Tensor Core multiplies small matrix tiles in one instruction. A warp
issues `mma.sync.m16n8k16`: a 16 × 16 fp16 tile of A times a 16 × 8 fp16
tile of B, accumulated in fp32, 4,096 flops per instruction. Measured, this
path sustains about 512 flops per SM per cycle, twice what the FMA lanes
can do.

The price is precision. The inputs are rounded to fp16, which has a 10-bit
mantissa, and that alone causes errors around 1e-3, more where terms
cancel. fp16 also has a much smaller range than FP32.

### Level 5: WMMA — 22.2 TFLOP/s, below the FMA kernels

Code: [`kernel_wmma`](https://github.com/vdeviatkov/hpc-math-core/blob/c0e9ac67e53a21632f342b3bcdb2dd319901c296/src/cuda/gemm_kernels.cuh#L741-L803), which calls `wmma_tile`.

The `wmma::` API wraps `mma.sync` in fragments. In this kernel each warp
owns one 16 × 16 output tile, a block of 2 × 8 warps covers 32 × 128, and
each fp32 tile is converted to fp16 on its way into shared memory. At
22.2 TFLOP/s it's slower than Levels 3 and 4.

A profile with 4 × 4 warps (a 64 × 64 tile, 14.5 TFLOP/s) shows why. The
Tensor pipe is busy only **12%** of the time, and **88%** of shared-memory
load wavefronts are bank conflicts: `wmma::load_matrix_sync` reads 16 rows
of a fragment, and with a 128-byte row pitch every row starts in the same
bank. On top of that, one fragment per warp and one k step per
synchronisation leave little work to overlap with anything.

### Level 6: raw `ldmatrix` + `mma.sync` — 18.6 TFLOP/s

Code: [`kernel_mma_ldmatrix`](https://github.com/vdeviatkov/hpc-math-core/blob/c0e9ac67e53a21632f342b3bcdb2dd319901c296/src/cuda/gemm_kernels.cuh#L877-L930).

The same tiles, one level lower. `ldmatrix` loads shared memory straight
into the registers `mma.sync` expects, and the kernel decides which address
each lane supplies. With the 2 × 8 warp block it runs 16% *below* Level 5;
with 4 × 4 warps it's 17% above (16.9 against 14.5 TFLOP/s). The structure
hasn't changed, and neither has the problem: in the 4 × 4 profile, 80% of
shared-memory load wavefronts are still bank conflicts. Changing the API does not resolve
the underlying data-layout problem.

### Level 7: pipelined Tensor Cores — 107.9 TFLOP/s

Code: [`kernel_wmma_pipelined`](https://github.com/vdeviatkov/hpc-math-core/blob/c0e9ac67e53a21632f342b3bcdb2dd319901c296/src/cuda/gemm_kernels.cuh#L995-L1052).

This kernel adopts the tiling and pipelining used in CUTLASS-style designs:

1. **128 × 128 block tile, k step 32.** Each synchronisation now covers 8×
   more work.
2. **64 × 32 outputs per warp,** as 4 × 2 fragments. Each k sub-step issues
   8 MMAs from 6 fragment loads, and each B fragment serves four A
   fragments. It's register tiling again, at fragment size.
3. **Double buffering with `cp.async`,** as in Level 3. `cp.async` copies
   bytes and can't convert them, so A and B are converted to fp16 in global
   memory first.
4. **Padded shared memory.** Each row gets 8 extra halves (16 bytes), the
   smallest pad that keeps `load_matrix_sync` and `cp.async` aligned. It's
   the fix from [part 3](sme2-cache-associativity.md) in a different memory.
   There, one extra cache line per row of B moved the rows into different
   cache sets; here, 16 extra bytes per row move them into different banks.

Padding alone is worth +24%. This was measured with Nsight Compute's
kernel-only timing, 32 × 64 warp tiles and 126 registers per thread; the
ladder below times the whole call at the measured parameters.

| Level 7 at N = 4096 | Unpadded | Padded |
|---|--:|--:|
| Shared-load bank conflicts, share of wavefronts | 85% | **1%** |
| Tensor pipe utilisation | 68% | **86%** |
| TFLOP/s | 80.8 | **100.5** |

In the per-level profile (32 × 64 warp tiles), the Tensor pipe is busy 86%
of the time and bank conflicts are down to 1%. Occupancy is 32%, two blocks
per SM, limited both by 118 registers per thread and by 37 KiB of shared
memory per block. DRAM traffic for the whole multiplication is 116 MB. That
is below the 134 MB compulsory minimum, because part of C is still in the
64 MiB L2 when the kernel ends and its write-back isn't counted. With
64 × 32 warp tiles the kernel reaches **107.9 TFLOP/s at N = 8192, 87% of
the measured Tensor Core peak and 91% of cuBLAS FP16** at the same size
(87% at N = 16384).

### Level 8: TMA and warp specialisation — 117.6 TFLOP/s

Code: [`kernel_tma`](https://github.com/vdeviatkov/hpc-math-core/blob/c0e9ac67e53a21632f342b3bcdb2dd319901c296/src/cuda/gemm_kernels.cuh#L1253-L1314), shared with the
low-precision formats of [part 5](lowp-gemm.md).

Level 7's Tensor pipe is 86% busy, but at N = 4096 its warps execute 222
million instructions to issue 34 million `mma` (32 × 64 profile). Every
thread computes addresses and issues a `cp.async` per 16 bytes, and every
fragment load goes through the padded-row arithmetic. Hopper and Blackwell
GPUs (sm_90 and later) can take that work off the warps:

1. **TMA, the Tensor Memory Accelerator.** A copy engine that walks a
   tensor described once on the host (`cuTensorMapEncodeTiled`). One
   instruction from one thread copies a whole 128 × 32-element tile from
   global to shared memory.
2. **Hardware swizzle instead of padding.** TMA can store each 64-byte row
   with its four 16-byte chunks permuted: chunk c of row r goes to position
   c XOR (r/2 mod 4). The eight rows an `ldmatrix` reads then land in eight
   different groups of banks, without any padding. In the kernel the XOR
   term is a constant per lane.
3. **Warp specialisation.** One producer warp only issues TMA copies. Four
   or eight consumer warps only run `ldmatrix` and `mma.sync`. They
   coordinate through two `mbarrier`s per pipeline stage: "full" completes
   when TMA has delivered the stage's data, and "empty" when every consumer
   warp has read it. The main loop has no `__syncthreads()`.
4. **64 × 64 warp tiles and a deep pipeline.** Each consumer warp issues 32
   `mma.sync` per 8 `ldmatrix.x4` (Level 7: 16 per 6 fragment loads of the
   same size). Four stages (128 × 256 tiles) or six (128 × 128) fill 96 KiB
   of shared memory, so only one block runs per SM, at 10% occupancy
   (128 × 128, 5 of 48 warps) or 19% (128 × 256, 9 warps). Latency is
   hidden by the stages in flight, not by other warps.
5. **Tile shape chosen by grid utilisation.** With one block per SM,
   blocks run in waves of 84. The 128 × 256 tile is usually faster, but a
   nearly empty final wave can erase that gain. The host selects 128 × 128
   when it improves wave utilisation by more than 5%: at N = 1024 and
   4096. It uses 128 × 256 at N = 2048 and from 8192 upward
   ([tile measurements](https://github.com/vdeviatkov/hpc-math-core/blob/main/docs/experiments/lowp/tuning_level8.csv)).

The whole kernel, [`kernel_tma`](https://github.com/vdeviatkov/hpc-math-core/blob/c0e9ac67e53a21632f342b3bcdb2dd319901c296/src/cuda/gemm_kernels.cuh#L1253-L1314), without its `#ifdef` guard
for GPUs older than sm_90. `TmaTile` holds the tile constants (block
rows `kBM`, stages, consumer warps, bytes per stage), `F` is the number
format, and `kKBytes = 64` is the bytes of k per stage. Lane 0 of the
producer warp fills the stages; the consumer warps wait on `full`,
compute, and release each stage through `empty`:

```cuda
template <typename F, typename TP, int BN>
__global__ void __launch_bounds__(TmaTile<TP, BN>::kThreads, 1)
kernel_tma(const __grid_constant__ CUtensorMap map_a, const __grid_constant__ CUtensorMap map_b,
           typename F::Out* __restrict__ C, int M, int K, int N) {
    using T = TmaTile<TP, BN>;
    extern __shared__ unsigned char smem_raw[];
    // The swizzle pattern is a function of the shared-memory address: stages
    // must start on a 1024-byte boundary (512 suffices for 64-byte swizzle).
    unsigned char* smem = smem_raw + ((1024 - (smem_addr(smem_raw) & 1023)) & 1023);
    auto stage_a = [&](int s) { return smem + s * T::kStageBytes; };
    auto stage_b = [&](int s) { return smem + s * T::kStageBytes + T::kStageA; };
    std::uint64_t* full  = reinterpret_cast<std::uint64_t*>(smem + T::kStages * T::kStageBytes);
    std::uint64_t* empty = full + T::kStages;

    const int2 tile   = grouped_tile<TP::GroupM>(M / T::kBM, N / BN);
    const int k_tiles = K * F::kBytes / kKBytes;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;

    if (threadIdx.x == 0) {
        for (int s = 0; s < T::kStages; ++s) {
            mbar_init(&full[s], 1);
            mbar_init(&empty[s], T::kConsumers);
        }
        mbar_init_fence();
    }
    __syncthreads();

    if (warp == T::kConsumers) {  // producer
        if (lane == 0) {
            for (int kt = 0; kt < k_tiles; ++kt) {
                const int s = kt % T::kStages;
                if (kt >= T::kStages)  // wait until every consumer has read the previous use of s
                    mbar_wait(&empty[s], (kt / T::kStages - 1) & 1);
                mbar_expect_tx(&full[s], T::kStageBytes);
                tma_load(stage_a(s), &map_a, &full[s], kt * kKBytes, tile.x * T::kBM);
                tma_load(stage_b(s), &map_b, &full[s], kt * kKBytes, tile.y * BN);
            }
        }
        return;
    }

    // Consumers: warp tile 64 x 64 = 4 m16 x 8 n8 mma tiles.
    const int wm = warp / T::kWarpsN * 64, wn = warp % T::kWarpsN * 64;
    typename F::Acc acc[4][8][F::kAccRegs] = {};
    for (int kt = 0; kt < k_tiles; ++kt) {
        const int s = kt % T::kStages;
        mbar_wait(&full[s], (kt / T::kStages) & 1);
        #pragma unroll
        for (int chunk = 0; chunk < kKBytes / 16; chunk += 2)
            warp_mma_k32<F, Swizzle64>(acc, stage_a(s), stage_b(s), wm, wn, chunk);
        __syncwarp();
        if (lane == 0)
            mbar_arrive(&empty[s]);  // after the mma that consumed every fragment of stage s
    }

    C += (static_cast<std::size_t>(tile.x) * T::kBM + wm) * N + static_cast<std::size_t>(tile.y) * BN + wn;
    store_acc<F>(C, N, acc);
}
```

The tile choice of item 5 is made on the host, in
[`launch_tma`](https://github.com/vdeviatkov/hpc-math-core/blob/c0e9ac67e53a21632f342b3bcdb2dd319901c296/src/cuda/gemm_kernels.cuh#L1457-L1471) with
[`wave_efficiency`](https://github.com/vdeviatkov/hpc-math-core/blob/c0e9ac67e53a21632f342b3bcdb2dd319901c296/src/cuda/gemm_kernels.cuh#L1448-L1451).

TMA tiles and non-transposing `ldmatrix` need rows that are contiguous
along k, so Level 8 takes B transposed (N × K, the "TN" layout). Its Matrix
wrapper transposes B while converting it to fp16, a conversion Level 7
needs anyway. The measured cuBLAS rates are similar for both layouts:
at N = 8192, 118.8 TFLOP/s on TN inputs (`bench_lowp_cuda_sm120a.csv`) and 118.3 on
untransposed inputs (`bench_gemm_cuda.json`). These separate runs show no
material layout advantage for cuBLAS.

| N = 4096, Nsight Compute | Level 7 (32 × 64 warp tiles) | Level 8 |
|---|--:|--:|
| Time, ms | 1.41 | **1.28** |
| Warp instructions executed | 222 M | **76 M** |
| Tensor pipe busy | 86% | **93%** |
| Shared-load bank conflicts, share of wavefronts | 1.1% | **0.02%** |
| Occupancy (warps active) | 32% | 10% |
| Registers per thread | 118 | 186 |

At N = 8192 (the 128 × 256 tile) the Tensor pipe is 99% busy
([`profile_level8_N8192.csv`](https://github.com/vdeviatkov/hpc-math-core/blob/main/docs/experiments/cuda-machine/profile_level8_N8192.csv)),
while the GEMM runs at 94% of the microbenchmark peak. These metrics measure different things: the counter counts busy cycles at whatever clock the
board holds under this load, and that clock wasn't logged.

Level 8 reaches **117.6 TFLOP/s at N = 8192 and 120.3 at N = 16384, 99% of
cuBLAS FP16** in the same run (118.3 and 121.2), and 95% and 97% of the
measured Tensor Core peak. Below N = 8192 cuBLAS stays ahead: Level 8
reaches 87% of it at N = 1024, 91% at N = 2048 (in part 5's run,
[`bench_lowp_cuda_sm120a.csv`](https://github.com/vdeviatkov/hpc-math-core/blob/main/docs/experiments/lowp/bench_lowp_cuda_sm120a.csv))
and 93% at N = 4096. Those are the sizes where Level 8's grid fills only
76–94% of its wave slots.

## The ladder, measured

![CUDA GEMM levels at N = 4096 against the measured peaks](assets/cuda-ladder.svg)

TFLOP/s from GPU event time, FP32 outputs. Levels 5 and 6 convert FP32
inputs inside the kernel; Levels 7 and 8 get inputs already converted to
fp16 (Level 8 with B as N × K):

| Level | Kernel | N = 1024 | 4096 | 8192 | Occupancy | Registers | Pipe busy | Shared-load conflicts |
|---|---|--:|--:|--:|--:|--:|--:|--:|
| 0 | naive | 3.6 | 3.7 | 3.3 | 100% | 32 | FMA 13% | — |
| 1 | shared-memory tiles | 3.3 | 3.4 | 3.4 | 100% | 40 | FMA 7% | 0% |
| 2 | register tile | 14.9 | 24.3 | 24.9 | 33% | 128 | FMA 50% | 47% |
| 3 | + double buffer | 17.9 | 26.6 | 27.2 | 32% | 128 | FMA 56% | 47% |
| 4 | + 128-bit loads | 16.3 | 28.4 | **29.8** | 33% | 128 | FMA 54% | 40% |
| 5 | WMMA (fp16) | 14.8 | 22.2 | 21.2 | 98% | 40 | Tensor 12% | 88% |
| 6 | `mma.sync` (fp16) | 16.3 | 18.6 | 17.9 | 97% | 40 | Tensor 14% | 80% |
| 7 | pipelined WMMA (fp16) | 63.3 | 104.7 | 107.9 | 32% | 118 | Tensor 86% | 1% |
| 8 | TMA + warp specialisation (fp16) | 72.7 | 106.7 | **117.6** | 10% | 186 | Tensor 93% | 0.02% |

Throughput: the measured parameters, median of 3
([data](https://github.com/vdeviatkov/hpc-math-core/blob/main/docs/experiments/cuda-machine/bench_gemm_cuda.json)).
Occupancy, registers, pipe and conflicts: Nsight Compute at N = 4096,
profiled with Level 2 at BK 16, Level 4 at 8 × 8 outputs per thread,
Levels 5–6 at 4 × 4 warps and Level 7 at 32 × 64 warp tiles
([sizes](https://github.com/vdeviatkov/hpc-math-core/blob/main/docs/kernels/cuda.md)).

Occupancy alone does not predict performance. In the profiled
configurations, Levels 5 and 6 occupy 97–98% of warp slots but reach only
15–17 TFLOP/s. Level 7 reaches 101 TFLOP/s at 32% occupancy; Level 8
reaches 107 at 10%. Better operand reuse, fewer bank conflicts and an
effective pipeline matter more here than the number of resident warps.

Against the vendor library (the cuBLAS rows call `gemm_cuda_cublas*` in
[`gemm.cu`](https://github.com/vdeviatkov/hpc-math-core/blob/main/src/cuda/gemm.cu)):

| TFLOP/s | N = 4096 | 8192 | 16384 |
|---|--:|--:|--:|
| Level 4, FMA cores | 28.4 | 29.8 | 28.5 |
| cuBLAS SGEMM, FMA cores | 38.2 | 38.7 | 38.9 |
| cuBLAS TF32, Tensor Cores | 56.9 | 60.1 | 60.5 |
| Level 7, FP16 Tensor Cores | 104.7 | 107.9 | 106.0 |
| **Level 8, FP16 Tensor Cores** | **106.7** | **117.6** | **120.3** |
| cuBLAS FP16, Tensor Cores | 115.0 | 118.3 | 121.2 |

### Small matrices and FP64

At N = 256 the register-tiled Levels 2–4 are the slowest of all, 0.7–0.9
TFLOP/s against 1.9 for Level 0, because a 128 × 128 block tile gives only
4 thread blocks for 84 SMs. The ranking settles from N = 1024.

In FP64 every kernel, cuBLAS DGEMM included, lands at 0.85–0.97 TFLOP/s from
N = 4096 up. That's about 1/64 of the FP32 rate, the FP64 throughput of
consumer Blackwell, and the ladder doesn't apply there.

## Correctness

Every kernel is checked element by element against a CPU reference
([`tests/test_gemm_cuda.cpp`](https://github.com/vdeviatkov/hpc-math-core/blob/main/tests/test_gemm_cuda.cpp)).
An element passes if its relative error is below 1e-4 for the FP32 kernels,
1e-10 for FP64 and 1e-2 for the fp16 Tensor Core and TF32 paths (with the
denominator clamped to at least 1), or if its absolute error is below
1e-3, 1e-9 or 1e-2. Inputs are uniform in [−1, 1].

Each kernel runs several square sizes between 17 and 512. Kernels with
bounds checks also run shapes with partial tiles in every dimension:
17 × 33 × 65, 129 × 37 × 131, and 132 × 68 × 260, which is a multiple of the
vector width but not of any tile. The fallback paths of Levels 4 and 7 get
shapes of their own. Level 8 also runs K = 544 (17 k-tiles, at least twice
around its stage ring) and 2688 × 96 × 1024 (84 blocks of the 128 × 256
tile).

## Limitations

- **One GPU.** RTX 5080, CUDA 13.2 / 13.4, driver 615.71. The clock moves
  with power and temperature (2.83–2.90 GHz here), and other boards will
  differ by more than that.
- **The fp16 levels aren't FP32 GEMMs.** They round inputs to a 10-bit
  mantissa, so their TFLOP/s can't be compared directly with the FP32 rows.
- **No autotuning.** Tile sizes come from one sweep on this GPU
  ([docs/kernels/cuda.md](https://github.com/vdeviatkov/hpc-math-core/blob/main/docs/kernels/cuda.md)),
  not from a per-problem search. The Matrix wrappers handle rectangular and
  empty shapes within their 32-bit indexing limit but are tuned for large
  square ones, and the raw device entry points of Levels 7 and 8 need exact
  tile multiples.
- **The FP64 microbenchmark reads low,** 0.82 TFLOP/s against 0.96 for the
  FP64 GEMMs. Its loop compiles with padding instructions between dependent
  FMAs, so the GEMM kernels are the better measure of the FP64 rate.

## Takeaways

1. **Measure the roof first.** With 59.7 TFLOP/s FP32 and 124.4 on the
   Tensor Cores measured, every later number is a percentage of something
   real.
2. **Add register reuse.** Moving loads from L1 to
   shared memory (Level 1) gained nothing. Giving each thread 64 outputs
   (Level 2) gained 6.6×.
3. **Count loads per useful operation, then count conflicts.** 128-bit
   shared reads doubled Level 4 by freeing registers. Padding each
   shared-memory row by 16 bytes made Level 7 24% faster.
4. **Tensor Cores need the same care.** Dropped into a structure built for
   FMAs, they ran slower than the FMAs. Restructured around them, they ran
   3.6× faster than the best FMA kernel (Level 7), and 3.9× with Level 8.
5. **Reduce the work around the arithmetic.** Level 8 uses the same matrix
   multiply instruction as Level 7. TMA moves the tiles and a producer warp
   schedules the copies, leaving consumer warps to load fragments and
   multiply them. This brings performance to 99% of cuBLAS at large N.

**Next:** [part 5](lowp-gemm.md) multiplies in bf16, fp16, INT8 and FP8,
on this GPU and on the CPUs, and measures what each format gains in speed
and costs in accuracy.

## Reproduce

```bash
git clone https://github.com/vdeviatkov/hpc-math-core && cd hpc-math-core
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build                          # includes every CUDA level
./build/benchmarks/cuda_peak                    # peaks and bandwidth
./build/benchmarks/bench_gemm_cuda              # every level, every size
# The published run uses -DCMAKE_CUDA_ARCHITECTURES=120a; the fp16 path is
# the same in a plain sm_120 build (the 'a' target matters only for part 5's FP8).
ncu --clock-control none -k regex:kernel_vectorized --launch-skip 1 --launch-count 1 \
    ./build/benchmarks/bench_gemm_cuda --benchmark_filter='CudaVectorized/f32/N=4096'
```

The kernels are in
[`src/cuda/gemm.cu`](https://github.com/vdeviatkov/hpc-math-core/blob/main/src/cuda/gemm.cu)
and [`src/cuda/gemm_kernels.cuh`](https://github.com/vdeviatkov/hpc-math-core/blob/main/src/cuda/gemm_kernels.cuh),
in level order. Raw data, profiles and method:
[experiments/cuda-machine](https://github.com/vdeviatkov/hpc-math-core/tree/main/docs/experiments/cuda-machine).
