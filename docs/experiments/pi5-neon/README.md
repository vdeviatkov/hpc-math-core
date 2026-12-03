# NEON on a Cortex-A76 (Raspberry Pi 5)

The NEON kernels (`gemm_simd_reordered<Q>`, `gemm_simd_blocked<Q>`,
`gemm_simd_packed<Q>`, [`simd.hpp`](../../../src/gemm/simd.hpp)) and the
scalar ladder on a second ARM core: a Cortex-A76 with 2 FMA pipes, against
the 4-pipe Apple M4 P-core in the [cpu-simd](../cpu-simd/README.md),
[tile-sweeps](../tile-sweeps/README.md), [block-sweeps](../block-sweeps/README.md)
and [packed-b](../packed-b/README.md) data. One thread, pinned to core 3.

## Machine and build

| | Raspberry Pi 5 Model B |
|---|---|
| CPU | 4 × Arm Cortex-A76 r4p1, 2.4 GHz (2.399 GHz measured, `core_clock.hpp`) |
| Caches | L1d 64 KiB and L2 512 KiB per core, L3 2 MiB shared (Raspberry Pi product brief; this kernel's sysfs reports no sizes) |
| ISA | ARMv8.2-A: `asimd`, `asimddp` (`sdot`), `asimdhp` (FP16 arithmetic); no `i8mm`, `bf16`, `asimdfhm` (`fmlal`), SVE or SME |
| OS | Raspberry Pi OS (Debian 12), Linux 6.6.20+rpt-rpi-2712 |
| Compiler | GCC 12.2, `-O3 -march=native -ffast-math -funroll-loops` (the project's Release flags) |
| Pinning | `taskset -c 3`, `performance` governor |
| Cooling and load | active cooler; 59–74 °C, `throttled=0x0` and 2.4 GHz in all 1,188 samples, load average ≈ 1.0 (the benchmark alone), [`thermal.log`](thermal.log) |

The low-precision GEMM kernels need bf16, `i8mm` and FHM together
([`isa.hpp`](../../../include/hpc/isa.hpp)) and are not built here;
`lowp_peak` measures the A76's FP16 and INT8 instructions alone.

## Files

| File | Program and run | What |
|---|---|---|
| [`fma_pi5.csv`](fma_pi5.csv) | `fma_peak` | FMA latency and throughput against the number of accumulators |
| [`lowp_peak_pi5.csv`](lowp_peak_pi5.csv) | `lowp_peak` | `fmla` f32, `fmla` f16 and `sdot` throughput |
| [`microkernel_pi5.csv`](microkernel_pi5.csv) | `simd_microkernel` | the library's micro-kernel on L1-resident data, packed B and B at row strides 256 and 1024 |
| [`ladder_pi5.csv`](ladder_pi5.csv) | `bench_gemm --benchmark_filter='^(Reordered\|Blocked\|NeonReordered\|NeonBlocked\|NeonPacked)/'`, 3 repetitions interleaved | the main table's kernels at the M4's default blocks, N = 64 … 4096 |
| [`naive_pi5.csv`](naive_pi5.csv) | `'^Naive/'`, one run | `gemm_naive` (N = 4096 takes 94 min in f64) |
| [`prefetch_pi5.csv`](prefetch_pi5.csv) | `'^(Blocked\|NeonBlocked)Pf[0-9]+/'`, one run | software prefetch at distances 2–16 |
| [`tiles_pi5.csv`](tiles_pi5.csv) | `'^NeonTile'`, 3 repetitions interleaved | every NEON register tile, M4 blocks |
| [`cmp_pi5.csv`](cmp_pi5.csv) | `'^Neon(Blocked\|Packed\|PackedA)Cmp/'`, 3 repetitions interleaved | blocked, packed B and packed A + B at the M4 blocks, N = 1000 … 4096 |
| [`packblock_pi5.csv`](packblock_pi5.csv) | `'^NeonPackBlock'`, one run | `gemm_simd_packed<Q>`: Mc ∈ {64 … 1024} × Kc ∈ {256, 512, 1024} × Nc ∈ {512, 1024, 2048}, N = 1024, 2000, 4096 |
| [`blocks_pi5.csv`](blocks_pi5.csv) | `'^NeonBlock[0-9]'`, one run | `gemm_simd_blocked<Q>`: TileM ∈ {48 … 1536} × TileK, TileN ∈ {128 … 1024}, N = 512, 1024, 4096 |
| [`a76_defaults_pi5.csv`](a76_defaults_pi5.csv) | built with `-DHPC_NEON_PARAMS=cortex-a76`, `'^Neon(Blocked\|Packed\|PackedA)(Cmp)?/'`, 3 repetitions interleaved | the library kernels at the A76 blocks chosen below |
| [`run_pi5.sh`](run_pi5.sh) | | the session script |

GFLOP/s is the `GFLOP/s` column; rows with 3 repetitions are read from
their `_mean` rows.

## Peaks

`fma_peak`, `lowp_peak` (cycles at 2.399 GHz):

| Instruction | Latency, cycles | Per cycle | Peak |
|---|--:|--:|--:|
| `fmla .4s` (f32) | 2 | 2 | 38.4 GFLOP/s |
| `fmla .2d` (f64) | 2 | 2 | 19.2 GFLOP/s |
| `fmla .8h` (f16) | 2 | 2 | 76.8 GFLOP/s |
| `sdot` (INT8 → INT32) | 1 | 2 | 153.6 GOP/s |

Two FMA pipes, and a chained accumulator is ready after 2 cycles (the
A76 forwards the accumulate operand late), so **4 independent accumulators
reach the peak**; the M4 needs about 16. INT8 through `sdot` is 4× FP32.

The micro-kernel (`simd_microkernel`, 6 × 4 tile unless noted) on
L1-resident data:

| B layout | f32, GFLOP/s (% of peak) | f64, GFLOP/s (% of peak) |
|---|--:|--:|
| packed | 36.4 (95%, 4 × 4) · 35.1 (91%, 6 × 4) | 17.4 (91%, 8 × 2) |
| rows 1 KiB apart (`ldb=256`) | 31.0 (81%) | 10.8 (56%) |
| rows 4 KiB apart (`ldb=1024`) | 15.5 (40%) | 4.7 (24%) |

B read in place at a 4 KiB row stride loses 55–75%. That is consistent
with the rows of a 256-step k tile mapping to few sets of the L1, the
mechanism of [part 3](../../articles/sme2-cache-associativity.md); no
cache counters were read here.

## Register tile

`tiles_pi5.csv`, `gemm_simd_blocked<Q>` at the M4 blocks. 6 × 4, the
M4's tile, is the best at N = 256 f32 and N = 4096 in both types. 8 × 3
leads at N = 512–1024, by up to 11% (f32 N = 1024: 14.1 against 12.6;
f64 N = 512: 7.1 against 6.1), and at N = 64 narrower tiles lead (2 × 8
f32, 4 × 4 f64). The A76 needs only 4 accumulators, so latency does not
favour large tiles here; what separates them is loads per FMA and how
each interacts with the cache blocks. The tiles were not re-swept at the
A76 blocks, and the A76 set keeps 6 × 4.

## Cache blocks

The M4 blocks leave `gemm_simd_packed<Q>` at 21.7 GFLOP/s f32 and 4.4 f64
at N = 4096, against ~31 and ~14.5 at N = 1024–2000. The geometric mean
of every `NeonPackBlock` cell ranks the blocks:

| Mc × Kc × Nc | f32 1024 / 2000 / 4096 | f64 1024 / 2000 / 4096 |
|---|---|---|
| 64 × 1024 × 2048 (best) | 31.4 / 32.0 / 27.8 | 14.8 / 14.8 / 12.4 |
| **64 × 1024 × 512** (chosen) | 31.6 / 31.8 / 27.6 | 14.7 / 14.7 / 12.1 |
| 128 × 1024 × 2048 | 31.6 / 32.1 / 27.7 | 15.0 / 14.9 / 7.1 |
| 256 × 512 × 512 (M4 default) | 30.8 / 31.4 / 22.1 | 14.2 / 14.2 / 4.5 |

Nc changes little (≤ 1%), so the chosen block keeps the smallest. Mc
decides f64 at N = 4096: 64 rows give 12.4, 128 give 7.1. Packing A as well
(`NeonPackedACmp`) also removes the drop at the M4 blocks (30.7 f32,
13.3 f64 at N = 4096), so the loss comes from reading A in place at a
power-of-two stride, which a short Mc limits; N = 2048 f64 drops too
(8.0) while 2000 and 4000 do not.

For `gemm_simd_blocked<Q>` every one of the 8 best blocks has TileK = 128
(M4: 256); TileM and TileN matter little. The chosen 768 × 128 × 512 is
within 1% of the best geometric mean.

Both k values are at the edge of their grid (Kc = 1024 is the largest
`NeonPackBlock` value, TileK = 128 the smallest `NeonBlock` value); a
wider sweep may find more.

## The A76 set

`-DHPC_NEON_PARAMS=cortex-a76` selects it in
[`simd_params.hpp`](../../../benchmarks/simd_params.hpp): 6 × 4 tile,
blocked 768 × 128 × 512, packed 64 × 1024 × 512. `a76_defaults_pi5.csv`
against the M4 set (`ladder_pi5.csv`, `cmp_pi5.csv`), GFLOP/s, means of
3 interleaved repetitions:

| Kernel | Set | N = 256 | N = 1024 | N = 2048 | N = 4096 |
|---|---|--:|--:|--:|--:|
| `gemm_simd_packed<Q>` f32 | M4 | 32.7 | 31.2 | 30.5 | 21.7 |
| | **A76** | 32.1 | 31.8 | 31.5 | **28.0** (73%) |
| `gemm_simd_packed<Q>` f64 | M4 | 15.3 | 14.2 | 8.0 | 4.4 |
| | **A76** | 15.3 | 15.0 | 13.1 | **12.0** (63%) |
| `gemm_simd_blocked<Q>` f32 | M4 | 31.5 | 12.7 | 10.0 | 3.3 |
| | **A76** | 30.5 | 17.9 | 11.8 | 5.7–9.4 ¹ |
| `gemm_simd_blocked<Q>` f64 | M4 | 10.4 | 4.8 | 1.6 | 1.4 |
| | **A76** | 12.8 | 5.7 | 4.8 | 1.6 |

¹ The three repetitions: 5.7, 6.1, 9.4 (CV 25%). Every packed cell has a CV
≤ 2%; the blocked kernel reads B in place and is the noisy one at N = 4096.

Packing A too stays flattest: `gemm_simd_packed<Q, true>` at the A76 set
runs at 31.1–31.6 f32 (81–82%) and 14.3–15.1 f64 (74–79%) from N = 1000
to 4096.

## Reproduce

```bash
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release            # M4 set
cmake -B build-a76 -G Ninja -DCMAKE_BUILD_TYPE=Release -DHPC_NEON_PARAMS=cortex-a76
cmake --build build && cmake --build build-a76 --target bench_gemm
taskset -c 3 ./build/benchmarks/fma_peak > fma.csv
taskset -c 3 ./build/benchmarks/bench_gemm --benchmark_format=csv \
    --benchmark_filter='^NeonPackBlock' > packblock.csv
taskset -c 3 ./build-a76/benchmarks/bench_gemm --benchmark_format=csv \
    --benchmark_filter='^Neon(Blocked|Packed|PackedA)(Cmp)?/' \
    --benchmark_repetitions=3 --benchmark_enable_random_interleaving=true > a76.csv
```

The full session is [`run_pi5.sh`](run_pi5.sh) (about 10 hours, most of it
`gemm_naive` at N = 4096 and the `NeonBlock` grid).
