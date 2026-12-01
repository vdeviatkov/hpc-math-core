---
title: "Matrix Multiplication in bf16, fp16, INT8 and FP8: What Changes on CPUs, SME2 and Tensor Cores"
description: "Compare bf16, fp16, INT8 and FP8 matrix multiplication on Apple M4, AMD Zen 5 and RTX 5080, including kernel changes, measured speed and accuracy."
date: 2026-10-16
series_part: 5
permalink: /articles/lowp-gemm.html
---
# Matrix multiplication in bf16, fp16, INT8 and FP8: what changes on CPUs, SME2 and Tensor Cores

*Measured on an Apple M4 Max (one P-core and its SME2 unit), an AMD Ryzen 9
9950X (one Zen 5 core) and an NVIDIA RTX 5080. The code is in
[hpc-math-core](https://github.com/vdeviatkov/hpc-math-core). This part
keeps the kernels of parts 1, 2 and 4 and changes only the number format.*

> **Matrix multiplication, from SIMD to Tensor Cores** · 1. [SIMD on CPU cores](simd-gemm.md) · 2. [The SME2 matrix unit](sme2-gemm.md) · 3. [Cache-set conflicts](sme2-cache-associativity.md) · 4. [GPUs: CUDA and Metal](gpu-gemm.md) · **5. Low-precision formats** (this article)

Parts 1–4 used FP32 matrices. Neural-network workloads also use 16-bit
floats (fp16 and bf16), 8-bit integers (INT8) and 8-bit floats (FP8).
Narrower inputs reduce storage and memory traffic, but their arithmetic
rate depends on the instruction and the accumulator format.

This article measures those trade-offs on the same CPUs and GPU, explains
the required kernel changes, and compares accuracy on controlled inputs.

**Key results**

- **The speed-up belongs to the instruction, not the bit count:** from
  **0.53× FP32** (bf16 on M4 NEON) through 1.0× (16-bit on M4 SME2) to
  **8.3×** (INT8 and FP8 on the RTX 5080).
- **The accumulator matters as much as the inputs.** Keeping the sums in
  fp16 doubles the speed on the RTX 5080 and M4 NEON, at an error that
  grows with K: 0.2% at K = 256, 1.9% at K = 16,384.
- **FP8 with FP32 accumulation reaches full rate through the block-scaled instruction**
  (497 against 249 TFLOP/s), which needs an `sm_120a` build. Using it took
  Level 8's FP8 from 233 to 387 TFLOP/s.
- **INT8 kernels:** 3,726 GOP/s on one M4 SME2 unit, 1,138 on one Zen 5
  core and 419 TOP/s on the RTX 5080 (98% of NVIDIA cuBLAS). One CUDA
  kernel template serves all five formats.

## The formats

| Format | Bits: sign / exponent / mantissa | Largest value | Largest relative rounding of one input | Typical accumulator |
|---|---|--:|--:|---|
| FP32 | 1 / 8 / 23 | 3.4 × 10³⁸ | 2⁻²⁴ ≈ 6 × 10⁻⁸ | FP32 |
| bf16 | 1 / 8 / 7 | 3.4 × 10³⁸ | 2⁻⁸ ≈ 3.9 × 10⁻³ | FP32 |
| fp16 | 1 / 5 / 10 | 65,504 | 2⁻¹¹ ≈ 4.9 × 10⁻⁴ | FP32 or fp16 |
| FP8 E4M3 | 1 / 4 / 3 | 448 | 2⁻⁴ ≈ 6 × 10⁻² | FP32 |
| INT8 | integer, with a scale | ±127 × scale | depends on the scale | INT32 |

bf16 keeps FP32's exponent and drops mantissa bits, so it has the same
range as FP32. fp16 keeps more mantissa and gives up range. E4M3 has about
one significant decimal digit. INT8 values are integers: a real matrix is
stored as `scale × q` with `q` in −127 … 127, and the scale is chosen per
row, per column or per tensor.

To see what that costs in a product, A (64 × K) and B (K × 64) are filled
with FP32 values uniform in [−1, 1) and the exact product is computed in
double. Each format then rounds the inputs (INT8 quantises them, with one
scale per row of A and per column of B) and accumulates the way the kernels
below do
([`lowp_accuracy`](https://github.com/vdeviatkov/hpc-math-core/blob/main/benchmarks/experiments/lowp_accuracy.cpp)):

| ‖C − C_exact‖ / ‖C_exact‖ | K = 256 | 1,024 | 4,096 | 16,384 |
|---|--:|--:|--:|--:|
| FP32 inputs, FP32 accumulation | 2.0 × 10⁻⁷ | 4.1 × 10⁻⁷ | 7.9 × 10⁻⁷ | 1.6 × 10⁻⁶ |
| fp16, FP32 accumulation | 2.6 × 10⁻⁴ | 2.7 × 10⁻⁴ | 2.6 × 10⁻⁴ | 2.7 × 10⁻⁴ |
| bf16, FP32 accumulation | 2.1 × 10⁻³ | 2.1 × 10⁻³ | 2.2 × 10⁻³ | 2.1 × 10⁻³ |
| INT8, per-row / per-column scales | 5.5 × 10⁻³ | 5.7 × 10⁻³ | 5.6 × 10⁻³ | 5.7 × 10⁻³ |
| FP8 E4M3, FP32 accumulation | 3.3 × 10⁻² | 3.4 × 10⁻² | 3.4 × 10⁻² | 3.4 × 10⁻² |
| fp16, **fp16 accumulation** | 2.3 × 10⁻³ | 4.6 × 10⁻³ | 9.5 × 10⁻³ | **1.9 × 10⁻²** |

For these inputs, wide-accumulator error is dominated by input rounding
and stays nearly constant as K increases. This is an experimental result,
not a general error bound. With fp16 accumulation, rounding during the sum
becomes more significant: error rises from 0.23% to 1.9% across the tested
K values. That row rounds after every addition; it does not model the
internal accumulation of a Tensor Core instruction.

Input distribution also matters. Normally distributed inputs raise INT8
error to 1.0–1.4 × 10⁻²: a few large values stretch the scale and leave
less precision for the rest. Acceptable error must be assessed for the
intended workload.

## What a format changes in a kernel

Parts 1–4 built every fast kernel the same way: a block of C held in
registers or accumulator tiles, updated by outer products of a column
segment of A and a row segment of B. Narrow inputs change three things.

**1. The instruction becomes a short dot product.** Narrow inputs are
multiplied into a 32-bit accumulator. To keep each 32-bit lane busy, the
instruction reads a group of G consecutive k values (G = 2 for 16-bit
inputs, 4 for 8-bit) and adds their dot product to the lane:

```text
FP32 FMA, per lane:          c += a[k] · b[k]
widening, per lane:          c += a[k]·b[k] + a[k+1]·b[k+1]                     G = 2 (bf16, fp16)
                             c += a[k]·b[k] + … + a[k+3]·b[k+3]                 G = 4 (INT8)
```

So each instruction does G times the multiply-adds of an FP32 FMA on the
same register width. SME2 works the same way per element of the outer
product: a widening `FMOPA` adds a dot product of length 2, instead of a
single product, to each element of a 16 × 16 FP32 tile.

**2. Packing has to group k.** The instruction needs the G values of one k
group side by side in the register. A's rows run along k, so in A they
already are. B's rows run along n, so the G values of a group are G rows
apart, and B has to be packed with G rows interleaved:

```text
row-major B (k down, n across)       packed B for G = 2: each 32-bit word = one k group of one column
k0:  b00 b01 b02 b03 …               [b00 b10] [b01 b11] [b02 b12] [b03 b13] …
k1:  b10 b11 b12 b13 …               [b20 b30] [b21 b31] [b22 b32] [b23 b33] …
k2:  b20 b21 b22 b23 …
k3:  b30 b31 b32 b33 …
```

In part 2, packing B was an optimisation that removed a cache-set conflict.
Here it's a requirement, because no load instruction can pull an
interleaved group out of row-major B. K also has to be padded to a multiple
of G, with zeros, which add nothing to the sums. On the CPUs both steps are
in one routine per unit: [`pack_b`](https://github.com/vdeviatkov/hpc-math-core/blob/c0e9ac67e53a21632f342b3bcdb2dd319901c296/src/gemm/simd.hpp#L364-L391) for AVX-512 and NEON,
which builds each word from G rows of B, and
[`zip_group`](https://github.com/vdeviatkov/hpc-math-core/blob/c0e9ac67e53a21632f342b3bcdb2dd319901c296/src/gemm/sme.hpp#L509-L537) for SME2, which does the same with NEON
zips.

**3. The accumulator width is a choice.** fp16 inputs can be summed in FP32
or in fp16. Where the hardware offers both, the fp16 form is twice as fast,
with the error the table above shows.

The CPU kernels below keep the structure of parts 1 and 2 (register tile,
cache blocking, packing) and change these three things. The GPU kernel
keeps the structure of part 4.

## The peaks

Every instruction was measured the way part 1's `fma_peak` measures FMAs: a
loop on constant registers with 1, 8 or 16 independent accumulators (1 or
4 ZA tiles on SME2) and no memory traffic
([`lowp_peak`](https://github.com/vdeviatkov/hpc-math-core/blob/main/benchmarks/experiments/lowp_peak.cpp);
GPU: [`cuda_peak`](https://github.com/vdeviatkov/hpc-math-core/blob/main/benchmarks/experiments/cuda_peak.cu)).
A multiply-add counts as 2 operations in every format, so the rates
compare directly:

![Peak multiply-add rate by input format, relative to FP32](assets/lowp-peaks.svg)

| Unit | Instruction | Inputs → accumulator | Latency, cycles | Peak | × FP32 |
|---|---|---|--:|--:|--:|
| M4 P-core, NEON | `FMLA .4s` | FP32 → FP32 | 3.4 | 135 GFLOP/s | 1 |
| | `FMLAL` | fp16 → FP32 | 4.0 | 143 | 1.05 |
| | `BFDOT` / `BFMMLA` | bf16 → FP32 | 2.8 / 4.9 | 71 | **0.53** |
| | `FMLA .8h` | fp16 → fp16 | 3.4 | 268 | 2.0 |
| | `SDOT` / `SMMLA` | INT8 → INT32 | 3.0 / 6.0 | 519 / 511 GOP/s | 3.8 |
| M4 SME2 unit | `FMOPA` (4 tiles) | FP32 → FP32 | 4.5 | 2,018 GFLOP/s | 1 |
| | widening `FMOPA`, `BFMOPA` | fp16, bf16 → FP32 | 9.1 | 2,014–2,018 | **1.0** |
| | `SMOPA` | INT8 → INT32 | 4.5 | 4,029 GOP/s | 2.0 |
| Zen 5 core, AVX-512 | `VFMADD231PS` | FP32 → FP32 | 4.0 | 358 GFLOP/s | 1 |
| | `VDPBF16PS` | bf16 → FP32 | 6.0 | 713 | 2.0 |
| | `VPDPBUSD` | u8 × s8 → INT32 | 4.0 | 1,435 GOP/s | 4.0 |
| RTX 5080, `mma.sync` | FMA cores (part 4) | FP32 → FP32 | | 59.7 TFLOP/s | 1 |
| | `m16n8k16` | fp16, bf16 → FP32 | | 124 | 2.1 |
| | `m16n8k16` | fp16 → fp16 | | 249 | 4.2 |
| | `m16n8k32` | E4M3 → FP32 | | 249 | 4.2 |
| | `m16n8k32 kind::mxf8f6f4.block_scale` | E4M3 → FP32 | | **497** | 8.3 |
| | `m16n8k32` | E4M3 → fp16 | | 497 | 8.3 |
| | `m16n8k32` | INT8 → INT32 | | 497 TOP/s | 8.3 |

Latency is measured with one accumulator, or one ZA tile on SME2. Ratios
compare measurements from the same run. FP32 peaks differ slightly from
earlier parts: 135 versus 142 GFLOP/s for M4 NEON, 2,018 versus 1,963 for
SME2, and 358 versus 362 for Zen 5.

The M4 core ran at 4.47 GHz here, compared with 3.94–3.99 GHz in part 2.
SME throughput increased by only 3% despite a 12% higher core clock, so
its rate does not track the core clock directly. SME latencies in this
table are expressed in core cycles.

Three results guide the kernel design.

**On the M4, the 16-bit float formats buy little or no compute.** On NEON,
`FMLAL` widens 4 fp16 values per instruction, the same 4 products as an
FP32 `FMLA`, at the same rate: fp16 storage at FP32 speed. `BFDOT` and
`BFMMLA` issue at 1 and 0.5 per cycle, where FP32 FMAs issue at nearly 4,
so bf16 computes at half FP32's rate. On the SME2 unit, the widening
`FMOPA` does twice the work of the FP32 one but takes twice as long (2.27
against 1.13 cycles per instruction with four tiles), so the peak is the
same. The 16-bit formats still halve the bytes that have to be loaded and
packed, which matters below. The arithmetic just isn't faster.

**The accumulator width is a second axis.** On NEON, fp16 → fp16
(`FMLA .8h`, 8 lanes) is twice as fast as FP32, and fp16 → FP32 isn't. On
the RTX 5080, a GeForce card, every `mma.sync` with an FP32 accumulator
runs at half the rate of its 16-bit-accumulator form: 124 against 249 for
fp16, and 249 against 497 for FP8. The exception is the block-scaled FP8
form (below), which runs at the full 497. INT8 accumulates in INT32 and
isn't affected.

**INT8 is the one format every unit speeds up:** 3.8× FP32 on NEON, 2× on
SME2, 4× on AVX-512, and the same 497 TOP/s as the fastest FP8 form on the
GPU.

## CPU kernels

The CPU kernels keep the structure of the FP32 kernels: a register tile of
C, three-level cache blocking and packing, with the k-group packing above
and block sizes chosen in bytes. Inputs are converted before timing;
these results assume the workload already stores them in the target format. Packing remains inside the
timed call, as in parts 1 and 2
([`bench_gemm_lowp`](https://github.com/vdeviatkov/hpc-math-core/blob/main/benchmarks/bench_gemm_lowp.cpp)).
Medians of 3 repetitions, one thread.

### Zen 5, AVX-512

Code: [`gemm_simd_lowp`](https://github.com/vdeviatkov/hpc-math-core/blob/c0e9ac67e53a21632f342b3bcdb2dd319901c296/src/gemm/simd.hpp#L699-L704), the driver
[`gemm_kgroup`](https://github.com/vdeviatkov/hpc-math-core/blob/c0e9ac67e53a21632f342b3bcdb2dd319901c296/src/gemm/simd.hpp#L562-L614), and the instruction structs
[`ZmmDot<bf16>`](https://github.com/vdeviatkov/hpc-math-core/blob/c0e9ac67e53a21632f342b3bcdb2dd319901c296/src/gemm/avx512.hpp#L80-L120) and
[`ZmmDot<int8_t>`](https://github.com/vdeviatkov/hpc-math-core/blob/c0e9ac67e53a21632f342b3bcdb2dd319901c296/src/gemm/avx512.hpp#L127-L166).

The micro-kernel is an 8 × 2-register tile (8 rows × 32 columns of C, 16
accumulators) with `VDPBF16PS` or `VPDPBUSD` in place of the FMA. Per k
group it loads two vectors of packed B (one 32-bit word per column) and
broadcasts one 32-bit word of A per row. That word holds G consecutive k
of one row, which are already contiguous in row-major A, so A is read in
place. Only B needs packing to match the instruction's layout.

`VPDPBUSD` multiplies *unsigned* bytes by signed bytes, and Zen 5 has no
signed × signed form. So B is packed as b + 128 (flipping each byte's sign
bit makes it unsigned), A stays signed, and the accumulators of row i start
at −128 · Σₖ A(i,k), which cancels the excess
([row offsets](https://github.com/vdeviatkov/hpc-math-core/blob/c0e9ac67e53a21632f342b3bcdb2dd319901c296/src/gemm/simd.hpp#L578-L587)). The result is exact.

The intrinsic `_mm512_dpbusd_epi32` exposed a compiler issue. GCC 13
surrounds every `VPDPBUSD` with register copies of its accumulator, which
makes 61 instructions per k group for 16 dot products. At Zen 5's two dot
products per cycle a k group needs 8 cycles, and 61 instructions in 8
cycles is right at the core's documented 8-wide dispatch. The front end therefore limited
throughput before the dot-product units reached their peak. Written as a one-instruction
`asm`, the loop is 30 instructions. (`VDPBF16PS` compiles without the
copies.) This is the multiply-add of
[`ZmmDot<int8_t>`](https://github.com/vdeviatkov/hpc-math-core/blob/c0e9ac67e53a21632f342b3bcdb2dd319901c296/src/gemm/avx512.hpp#L127-L166):

```cpp
template <> struct ZmmDot<std::int8_t> {
    using Acc  = __m512i;   // 16 INT32 accumulators
    using AReg = __m512i;   // one 32-bit word of A (4 INT8), broadcast to every lane
    using BReg = __m512i;   // 16 words of packed B
    // ... the other members: loads, stores, edge masks
    static Acc madd(Acc acc, AReg a, BReg b, int, int) {
        asm("vpdpbusd %2, %1, %0" : "+v"(acc) : "v"(b), "v"(a));   // per lane: 4 u8(B) · s8(A) products
        return acc;
    }
};
```

All three kernels, in one session:

| GFLOP/s or GOP/s | N = 256 | 1,024 | 2,048 | 4,096 | % of peak at N = 4,096 |
|---|--:|--:|--:|--:|--:|
| FP32, `gemm_simd_blocked<Zmm>` | **325** | 311 | 302 | 295 | 82% |
| bf16 | 619 | **638** | 606 | 574 | 81% |
| INT8 | 824 | **1,138** | **1,138** | 1,038 | 72% |

At N = 4,096, bf16 is 1.9× and INT8 3.5× faster than FP32. Best size
against best size, they're 2.0× and 3.5×, against peak ratios of 2.0 and
4.0. bf16 and INT8 drop from N = 2,048 to 4,096 (−5% and −10%), mostly
because A is read in place: at N = 4,096 its rows are 8 or 4 KiB apart,
the stride conflict from part 1. At N = 4,000, the same size without the
power-of-two stride, they lose only 1.3% and 4.1% against N = 2,048 (bf16
619.7, INT8 1,137, against 596.5 and 1,073 at 4,096;
[data](https://github.com/vdeviatkov/hpc-math-core/blob/main/docs/experiments/lowp/sweeps-zen5/stride_4000_vs_4096.txt)).

### Apple M4, NEON

Code: [`gemm_simd_lowp`](https://github.com/vdeviatkov/hpc-math-core/blob/c0e9ac67e53a21632f342b3bcdb2dd319901c296/src/gemm/simd.hpp#L699-L704) with
[`QMmla<bf16>`](https://github.com/vdeviatkov/hpc-math-core/blob/c0e9ac67e53a21632f342b3bcdb2dd319901c296/src/gemm/neon.hpp#L143-L176),
[`QMmla<int8_t>`](https://github.com/vdeviatkov/hpc-math-core/blob/c0e9ac67e53a21632f342b3bcdb2dd319901c296/src/gemm/neon.hpp#L178-L207),
[`QFmlal<fp16>`](https://github.com/vdeviatkov/hpc-math-core/blob/c0e9ac67e53a21632f342b3bcdb2dd319901c296/src/gemm/neon.hpp#L216-L256) and
[`QFmlaF16<fp16>`](https://github.com/vdeviatkov/hpc-math-core/blob/c0e9ac67e53a21632f342b3bcdb2dd319901c296/src/gemm/neon.hpp#L258-L294).

`BFMMLA` and `SMMLA` aren't vector FMAs but tiny matrix multiplications.
Each takes a 2 × G block of A and a G × 2 block of B, one 128-bit register
each (G = 4 for bf16, 8 for INT8), and adds their 2 × 2 product to a 2 × 2
tile of C held in one register. The micro-kernel arranges 16 such tiles
into an 8 × 8 block of C: per k group, 4 registers of A (row pairs) and 4
of B (column pairs) feed 16 instructions. It's part 1's outer product
again, at the granularity of 2 × 2 tiles. `FMLAL` uses a 4 × 6 tile and
`FMLA .8h` a 4 × 5 tile, each the fastest shape its registers allow (part
1's FP32 kernel uses 6 × 4;
[sweeps](https://github.com/vdeviatkov/hpc-math-core/blob/main/docs/kernels/sizing.md)).

| GFLOP/s or GOP/s | N = 256 | 1,024 | 2,048 | 4,096 | % of peak at N = 4,096 |
|---|--:|--:|--:|--:|--:|
| FP32, `gemm_simd_blocked<Q>` | **122** | 121 | 118 | 100 | 74% |
| bf16, `BFMMLA` | 65 | 65 | **66** | **66** | 93% |
| fp16 → FP32, `FMLAL` | 117 | 122 | **123** | **123** | 86% |
| fp16 → fp16, `FMLA .8h` | 213 | 235 | **236** | 233 | 87% |
| INT8, `SMMLA` | 444 | 490 | **501** | 484 | 95% |

(All rows from one session, each kernel at its measured tile and cache
block;
[data](https://github.com/vdeviatkov/hpc-math-core/blob/main/docs/experiments/lowp/bench_lowp_m4.json).)

The kernels follow the peaks:

- **bf16** is the slowest kernel in the table, even though it runs at 93%
  of its instruction's rate.
- **`FMLAL`** has FP32's arithmetic rate and moves half the bytes. With its
  4 × 6 tile it matches the FP32 kernel: 122 against 121 GFLOP/s at
  N = 1,024, and 123 against 100 at 4,096, where B's stride slows FP32.
- **fp16 accumulation** runs at 1.9–2.0× FP32 at N = 1,024–2,048.
- **`SMMLA`** runs at 98% of its own peak (97% of `SDOT`'s) and 4.0–4.2×
  the FP32 kernel at N = 1,024–2,048. An 8 × 8 block of C needs only 8
  registers of operands per 16 instructions, so loads never limit it.

### Apple M4, SME2

Code: `gemm_sme<fp16 | bf16 | int8_t>`, which is part 2's
[`blocked_driver`](https://github.com/vdeviatkov/hpc-math-core/blob/c0e9ac67e53a21632f342b3bcdb2dd319901c296/src/gemm/sme.hpp#L746-L830) and
[`macro_kernel`](https://github.com/vdeviatkov/hpc-math-core/blob/c0e9ac67e53a21632f342b3bcdb2dd319901c296/src/gemm/sme.hpp#L699-L725).

This is part 2's kernel with the widening instruction. Four ZA tiles,
arranged 1 × 4 (part 2's measured shape), hold a 16 × 64 FP32 (or INT32)
block of C, and each k group issues four widening `FMOPA`s (fp16, bf16) or
`SMOPA`s (INT8). The packed strips hold one 32-bit word per row and k
group. A is packed with part 2's NEON 4 × 4 transposes
([`pack_a`](https://github.com/vdeviatkov/hpc-math-core/blob/c0e9ac67e53a21632f342b3bcdb2dd319901c296/src/gemm/sme.hpp#L482-L504)), now of 32-bit words that each carry G
inputs, and B by zipping G rows together
([`pack_b`](https://github.com/vdeviatkov/hpc-math-core/blob/c0e9ac67e53a21632f342b3bcdb2dd319901c296/src/gemm/sme.hpp#L544-L567), [`zip_group`](https://github.com/vdeviatkov/hpc-math-core/blob/c0e9ac67e53a21632f342b3bcdb2dd319901c296/src/gemm/sme.hpp#L509-L537)). The blocks keep
part 2's sizes in bytes: Kc = 4,096 16-bit or 8,192 INT8 elements, so an A
block is still 8 MiB.

| GFLOP/s or GOP/s, one thread | N = 256 | 1,024 | 2,048 | 4,096 | % of peak at N = 4,096 |
|---|--:|--:|--:|--:|--:|
| FP32, `gemm_sme` | 767 | 1,575 | 1,584 | **1,614** | 80% |
| fp16 → FP32 | 969 | 1,751 | 1,842 | **1,854** | 92% |
| bf16 → FP32 | 972 | 1,752 | 1,848 | **1,853** | 92% |
| INT8 → INT32 | 1,604 | 3,377 | 3,676 | **3,726** | 92% |

(One session,
[data](https://github.com/vdeviatkov/hpc-math-core/blob/main/docs/experiments/lowp/bench_lowp_m4.json).)

The 16-bit kernels are 11–17% faster than FP32 from N = 1,024 on, even
though their peak is the same. With the same block sizes in bytes, every k
step loads the same 256 bytes of A and B but does twice the multiply-adds,
and packing moves half the bytes per operation. The relative cost of loads and
packing falls, and the widening kernels run closer to the unit's peak:
92% against 80% at N = 4,096. INT8 doubles the arithmetic and keeps the
same efficiency, for 2.3× the FP32 kernel at N = 2,048.

## The GPU kernel

Code: [`kernel_lowp`](https://github.com/vdeviatkov/hpc-math-core/blob/c0e9ac67e53a21632f342b3bcdb2dd319901c296/src/cuda/gemm_kernels.cuh#L1173-L1208), [`kernel_tma`](https://github.com/vdeviatkov/hpc-math-core/blob/c0e9ac67e53a21632f342b3bcdb2dd319901c296/src/cuda/gemm_kernels.cuh#L1253-L1314) and
the format structs (below); API in
[`cuda.hpp`](https://github.com/vdeviatkov/hpc-math-core/blob/main/src/gemm/cuda.hpp).

On the GPU the k grouping happens inside the instruction. An `mma.sync`
fragment of an 8-bit operand holds 4 consecutive k values per 32-bit
register, and of a 16-bit operand, 2. Part 4's Level 6 loaded B with
`ldmatrix .trans`, which transposes 16-bit elements on their way out of
shared memory. On 8-bit data it would move pairs of k values together, not
single ones.

So this kernel takes both operands **K-major**: A as M × K row-major, and B
transposed, N × K row-major. Then every shared-memory tile, in every
format, is "rows of K bytes", and one non-transposing `ldmatrix.x4` loads a
fragment of any of them. A 16-row × 32-byte A fragment is 16 k values of
fp16 or 32 of INT8, and the register layout `mma.sync` expects is the same
for `m16n8k16` (16-bit) and `m16n8k32` (8-bit). One kernel template serves
all five formats; the format only supplies the instruction:

| Format | Instruction | Accumulator |
|---|---|---|
| [bf16](https://github.com/vdeviatkov/hpc-math-core/blob/c0e9ac67e53a21632f342b3bcdb2dd319901c296/src/cuda/gemm_kernels.cuh#L644-L655) | `mma.sync.m16n8k16.row.col.f32.bf16.bf16.f32` | 4 FP32 per lane |
| [fp16](https://github.com/vdeviatkov/hpc-math-core/blob/c0e9ac67e53a21632f342b3bcdb2dd319901c296/src/cuda/gemm_kernels.cuh#L656-L667) | `mma.sync.m16n8k16.row.col.f32.f16.f16.f32` | 4 FP32 |
| [fp16 → fp16](https://github.com/vdeviatkov/hpc-math-core/blob/c0e9ac67e53a21632f342b3bcdb2dd319901c296/src/cuda/gemm_kernels.cuh#L668-L679) | `mma.sync.m16n8k16.row.col.f16.f16.f16.f16` | 2 registers of fp16 pairs |
| [INT8](https://github.com/vdeviatkov/hpc-math-core/blob/c0e9ac67e53a21632f342b3bcdb2dd319901c296/src/cuda/gemm_kernels.cuh#L680-L691) | `mma.sync.m16n8k32.row.col.s32.s8.s8.s32` | 4 INT32 |
| [FP8 E4M3](https://github.com/vdeviatkov/hpc-math-core/blob/c0e9ac67e53a21632f342b3bcdb2dd319901c296/src/cuda/gemm_kernels.cuh#L692-L717) | `mma.sync.m16n8k32.row.col.f32.e4m3.e4m3.f32`, or the block-scaled form (below) | 4 FP32 |

The rest is part 4's Level 7, written with raw `mma.sync` instead of WMMA:
a 128 × 128 block tile, 64 bytes of K per stage, 8 warps of 64 × 32
(Level 7: 32 × 64), `cp.async` double buffering, and shared-memory rows
padded by 16 bytes ([`PaddedRows`](https://github.com/vdeviatkov/hpc-math-core/blob/c0e9ac67e53a21632f342b3bcdb2dd319901c296/src/cuda/gemm_kernels.cuh#L1089-L1092)). With the resulting
80-byte stride, the eight 16-byte
rows an `ldmatrix` phase reads start in banks 0, 20, 8, 28, 16, 4, 24 and
12, and never conflict. Two settings were chosen by measurement on all
formats at N = 4,096 to 16,384
([`tuning_cp_async.csv`](https://github.com/vdeviatkov/hpc-math-core/blob/main/docs/experiments/lowp/tuning_cp_async.csv)):

- **Two pipeline stages.** Three stages need 60 KiB of
  shared memory per block, so only one block fits in an SM's 100 KiB. Two
  stages (40 KiB) fit two blocks, and measured 8–18% faster in every
  format.
- **Grouped block order.** Blocks are numbered so that consecutive blocks
  walk down 8 rows of tiles before moving right. The blocks resident at one
  time then share a few strips of A and of B, which stay in the 64 MiB L2.
  In row-major order, each row of tiles streams all of B through L2 again.
  The faster the format, the more this matters: at N = 16,384, INT8 goes
  from 181 to 308 TOP/s and bf16 from 97 to 110 TFLOP/s. The whole
  mapping is [`grouped_tile`](https://github.com/vdeviatkov/hpc-math-core/blob/c0e9ac67e53a21632f342b3bcdb2dd319901c296/src/cuda/gemm_kernels.cuh#L1076-L1083):

  ```cuda
  template <int GROUP_M>
  __device__ __forceinline__ int2 grouped_tile(int tiles_m, int tiles_n) {
      const int per_group = GROUP_M * tiles_n;               // blocks in a group of GROUP_M tile rows
      const int first_m   = blockIdx.x / per_group * GROUP_M;
      const int group_m   = min(tiles_m - first_m, GROUP_M); // the last group may be shorter
      const int in_group  = blockIdx.x % per_group;
      return {first_m + in_group % group_m, in_group / group_m};  // walk down, then right
  }
  ```

The second kernel is [part 4's Level 8](gpu-gemm.md), `kernel_tma`, with
the same format structs. A producer warp loads each 128- or 256-row ×
64-byte tile with one TMA instruction into hardware-swizzled shared memory,
and four or eight consumer warps of 64 × 64 run only `ldmatrix` and
`mma.sync`, synchronised by `mbarrier`s through a 4- or 6-stage pipeline.
Having both operands K-major is what lets TMA serve every format: a tile is
always 64 bytes of k per row, whatever the element width.

### Results

GPU-event time of the GEMM alone, as in part 4, with inputs already in the
target format on the GPU
([`bench_gemm_lowp_cuda`](https://github.com/vdeviatkov/hpc-math-core/blob/main/benchmarks/bench_gemm_lowp_cuda.cpp)).
cuBLAS is called through `cublasGemmEx`, and through `cublasLtMatmul` for
FP8. Medians of 3:

| TFLOP/s or TOP/s, N = 8,192 | cp.async kernel | Level 8 (TMA) | cuBLAS | Level 8 ÷ cuBLAS | Level 8, % of peak |
|---|--:|--:|--:|--:|--:|
| bf16 → FP32 | 108.7 | **117.8** | 120.1 | 98% | 95% |
| fp16 → FP32 | 107.7 | **117.3** | 118.8 | 99% | 94% |
| fp16 → fp16 | 150.3 | **205.8** | 202.0 | 102% | 83% |
| INT8 → INT32 | 298.3 | **408.2** | 419.0 | 97% | 82% |
| FP8 → FP32, block-scaled `mma` (`sm_120a` build) | 291.4 | **387.3** | 399.9 | 97% | 78% |
| FP8 → FP32, sm_89 `mma` (plain `sm_120` build) | 213.6 | **232.8** | | | 94% |

For comparison, part 4's FP32 results on the same GPU are 38.9 TFLOP/s for
cuBLAS SGEMM on the FMA cores and 59.2 for cuBLAS TF32 on the Tensor Cores.
INT8 and FP8 run 6.5–7× faster than TF32, in cuBLAS and in Level 8 alike.
At N = 16,384 every figure is within 3% of N = 8,192: Level 8 reaches 120.5
(bf16), 209.6 (fp16 → fp16), 419.0 (INT8) and 398.0 (FP8), 97–103% of
cuBLAS. At small sizes Level 8 leads in the 8-bit formats: at N = 1,024 it
reaches 192 TOP/s against cuBLAS's 162 (INT8) and 171 (FP8).

### FP8: reaching full rate with FP32 accumulation

The first FP8 kernel used the `mma.sync … e4m3.e4m3.f32` instruction that
came with the previous generation (sm_89). It reached 214 TFLOP/s, 86% of
that instruction's measured 249, while cuBLAS reached 400, above the
instruction's ceiling. Nsight Compute showed what cuBLAS actually runs:
`QMMA.SF.16832.F32.E4M3.E4M3.E8`, a **block-scaled** MMA (the "MX"
microscaling formats). It multiplies each group of 32 elements along k by
a power-of-two scale stored as an 8-bit exponent (UE8M0), and it runs at
the full 497 TFLOP/s with an FP32 accumulator. With every scale set to
2⁰ = 1 it computes the plain product:

{% raw %}
```cuda
struct Fp8 {
    using Acc = float;
    // ... sizes and the output type
    /// c += a * b, e4m3 inputs, fp32 accumulate (the sm_120a branch)
    __device__ static void mma(Acc* c, const unsigned* a, const unsigned* b) {
        const unsigned scale          = 0x7f7f7f7fu;  // UE8M0 127 = 2^0, in every byte
        const unsigned short selector = 0;            // which byte of `scale` (one scale per operand row)
        asm volatile("mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X"
                     ".f32.e4m3.e4m3.f32.ue8m0 "
                     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {%11,%11}, %10, {%11,%11};\n"
                     : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                     : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(scale),
                       "h"(selector));
    }
};
```
{% endraw %}

The instruction exists only for the architecture-specific target
`sm_120a` (CMake: `CMAKE_CUDA_ARCHITECTURES=120a`); a plain `sm_120` build
can't emit it. The kernel uses it when built for that target (the
[`Fp8`](https://github.com/vdeviatkov/hpc-math-core/blob/c0e9ac67e53a21632f342b3bcdb2dd319901c296/src/cuda/gemm_kernels.cuh#L692-L717) format struct), and the FP8
GEMM goes from 214 to 291 TFLOP/s in the cp.async kernel and from 233 to
387 in Level 8, with identical results. Without it, FP8's peak on this GPU
is no higher than fp16 with fp16 accumulation (249), and its inputs are far
coarser than bf16's.

### What Level 8 removes

The cp.async kernel reaches 87% of the peak and 90–91% of cuBLAS in bf16
and fp16 with FP32 accumulation. But the three formats whose instruction is
twice as fast (fp16 → fp16 at 249, INT8 and FP8 at 497) reach only 150, 298
and 291, 71–74% of cuBLAS. They issue the same number of `mma` instructions
per byte of shared memory as the 16-bit formats: one `ldmatrix.x4` delivers
16 k values of fp16 or 32 of INT8, enough for one instruction either way.
Those instructions just finish twice as fast, so everything else in the
loop has to go twice as fast too: address arithmetic, `cp.async` issue,
`ldmatrix` issue. Nsight Compute at N = 8,192
([`ncu_lowp_N8192.csv`](https://github.com/vdeviatkov/hpc-math-core/blob/main/docs/experiments/lowp/ncu_lowp_N8192.csv)):

| N = 8,192 | | cp.async kernel | Level 8 | cuBLAS |
|---|---|--:|--:|--:|
| FP8 | warp instructions | 546 M | 319 M | 232 M |
| | of which `mma` | 134 M | 134 M | 134 M |
| | Tensor pipe busy | 65% | 93% | 95% |
| | time, ms | 3.72 | 2.67 | 2.60 |
| bf16 | warp instructions | 1,099 M | 656 M | 600 M |
| | Tensor pipe busy | 90% | 99% | 98% |

All three run the same 134 million FP8 `mma` (268 million for bf16). What
differs is everything around them. Three quarters of the cp.async kernel's
instructions are outside the `mma`: copies, address arithmetic, `ldmatrix`
and loop control. Its Tensor pipe is 65% busy. Level 8 hands the copies to
the TMA engine and the address arithmetic to the swizzle, and the pipe is
93% busy. cuBLAS's FP8 and INT8 kernels
(`nvjet_sm120_…_256x128x128_…_tmaAB…`) use the same TMA loads with larger
256 × 128 × 128 tiles and fewer instructions still. For the faster formats,
reducing this supporting work is essential to approaching peak throughput.

## Correctness

Every kernel is compared with a reference on the same converted inputs,
with products summed in double (or exactly in 64-bit integers for INT8).
That separates the kernel's own error from the input rounding measured
above
([`tests/test_gemm_lowp.cpp`](https://github.com/vdeviatkov/hpc-math-core/blob/main/tests/test_gemm_lowp.cpp),
[`tests/test_gemm_lowp_cuda.cpp`](https://github.com/vdeviatkov/hpc-math-core/blob/main/tests/test_gemm_lowp_cuda.cpp)):

- **INT8:** exact equality, every element.
- **FP32 accumulation:** |C − C_ref| ≤ 2 · K · u · Σₖ |A(i,k) · B(k,j)|
  with u = 2⁻²⁴, the standard bound for a sum of K terms in any order.
  Tensor Cores don't add in IEEE FP32 order, so this is checked rather than
  assumed. In the GPU test's shapes (K ≤ 4,100) the worst element used
  7.5 · 2⁻²⁴ · Σ|ab|, and the benchmark's sampled error at K = 16,384 is
  about 13 · 2⁻²⁴ · Σ|ab|, both far inside the bound.
- **fp16 accumulation:** the same bound with u = 2⁻¹¹.
- **Shapes:** partial register tiles in every dimension, K not a multiple
  of the k group, K across cache blocks and pipeline stages (up to 8,195),
  and empty matrices. On the GPU, shapes that aren't tile multiples, which
  the wrapper pads with zeros. C is pre-filled with junk, so a kernel that
  adds to C instead of overwriting it fails.
- **Conversions:** fp16, bf16 and E4M3 round-trips are checked for every
  bit pattern. Rounding is to nearest, ties to even, as in hardware.

The CPU tests pass on both machines (SME2 and NEON on the M4, AVX-512 on
Zen 5), and the CUDA tests pass for both kernels and cuBLAS in both builds.
The GPU benchmark also checks 256 sampled elements at the benchmarked size.
In the recorded runs, both kernels and cuBLAS report the same maximum
sampled error for every format and size. This agreement on sampled elements
does not establish identical results for every output.

## Limitations

- **Square matrices, one thread per CPU.** Inference workloads are often
  thin (small M), and this article doesn't measure that shape.
- **Scales are outside the kernels.** The INT8 and FP8 kernels multiply the
  stored values. A real quantised GEMM also applies per-row, per-column or
  per-block scales, usually in the epilogue. The block-scaled FP8 kernel
  sets every hardware scale to 1.
- **No FP8 on the CPUs**, and no 4-bit formats anywhere. Neither the M4 nor
  Zen 5 has FP8 arithmetic.
- **One GPU.** These instruction-rate ratios were measured on an RTX
  5080. They should not be assumed for other consumer or data-centre GPUs;
  accumulator throughput and supported instructions vary by architecture.
- **The M4 ran with background load** (load average 2–11 across runs).
  Repetitions agreed within 1%, but treat M4 figures as ±5%, as in parts 1
  and 2.
- **The Zen 5 INT8 kernel** reaches 79% of its peak at its best sizes
  (N = 1,024 and 2,048), against bf16's 90% (N = 1,024). Counted with
  `perf`, it issues 1.56 other instructions (loads, broadcasts, the sign
  flip) per `VPDPBUSD`, against bf16's 0.95 per `VDPBF16PS`. At an IPC of
  4.1 that allows 1.6 multiply-accumulates per cycle, 80% of the
  two-per-cycle peak
  ([data](https://github.com/vdeviatkov/hpc-math-core/blob/main/docs/experiments/zen5-counters/lowp_mix.txt)).

## Takeaways

1. **Measure the instruction, not the format.** The same bf16 inputs run
   at 0.53× FP32 on M4 NEON and 2× on Zen 5, and on M4 NEON fp16 runs at 1×
   or 2× depending on the accumulator. The bit count predicts memory
   traffic, not the arithmetic rate.
2. **Narrow inputs change the packing.** Every widening instruction needs G
   consecutive k values side by side, so B has to be packed with rows
   interleaved and K padded to a whole group. On the GPU, a K-major B lets
   one kernel serve both 8- and 16-bit formats.
3. **The accumulator is a second precision.** fp16 accumulation doubles the
   speed where it's offered, and adds an error that grows with K.
4. **Halving the bytes helps even at equal peak.** On M4 SME2, the fp16 and
   bf16 kernels run 11–17% faster than FP32 on an equally fast instruction,
   because loads and packing shrink.
5. **The faster the arithmetic, the more everything else costs.** The
   cp.async kernel reaches 90–91% of cuBLAS where the instruction is slow,
   and 71–74% where it's fast: the issue overhead that used to hide behind
   the math no longer does. Level 8 moves tiles with TMA and leaves the
   compute warps nothing but `mma`, for 97–102% of cuBLAS in every format
   at N = 8,192.

## Across the series

Across [CPU SIMD](simd-gemm.md), [SME2](sme2-gemm.md) and
[CUDA and Metal](gpu-gemm.md), the kernel structure remains consistent: keep a
block of C in accumulators, provide enough independent work to cover
instruction latency, and reuse operands before loading them again.
[Cache layout](sme2-cache-associativity.md) determines whether that reuse
is effective. Narrow formats add a further decision: choose the input and
accumulator precision together, then measure both throughput and error.

## Reproduce

```bash
git clone https://github.com/vdeviatkov/hpc-math-core && cd hpc-math-core
cmake -B build -DCMAKE_BUILD_TYPE=Release -DHPC_ENABLE_SME=ON           # Apple M4
cmake -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=120a   # x86 + RTX 50
cmake --build build --parallel
ctest --test-dir build
./build/benchmarks/lowp_peak                    # CPU instruction peaks
./build/benchmarks/cuda_peak                    # GPU peaks, per format
./build/benchmarks/lowp_accuracy                # accuracy cost of each format
./build/benchmarks/bench_gemm_lowp              # CPU kernels
./build/benchmarks/bench_gemm_lowp_cuda         # GPU kernel and cuBLAS
```

Raw data and method:
[experiments/lowp](https://github.com/vdeviatkov/hpc-math-core/tree/main/docs/experiments/lowp).
