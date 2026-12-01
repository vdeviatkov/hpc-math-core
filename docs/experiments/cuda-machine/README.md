# RTX 5080: measured limits and per-level profiles

Raw data behind the article
[*Matrix multiplication on GPUs*](../../articles/gpu-gemm.md) (Part I, CUDA).
NVIDIA GeForce RTX 5080 (sm_120, 84 SMs), driver 615.71.09, VBIOS
98.03.3B.00.B4, Ubuntu 24.04, host idle. The GEMM run and the tile sweeps
used CUDA 13.4; the peaks and profiles CUDA 13.2.

| File | Program | What it measures |
|---|---|---|
| [`peak.csv`](peak.csv) | [`cuda_peak`](../../../benchmarks/experiments/cuda_peak.cu) | FP32 / FP64 FMA, FP16 Tensor Core (`mma.sync.m16n8k16`, fp32 accumulate) and DRAM copy rates |
| [`clocks.csv`](clocks.csv) | `cuda_peak hold <test> 8` + `nvidia-smi` | SM and memory clock, power and temperature under each load |
| [`bench_gemm_cuda.json`](bench_gemm_cuda.json), [`bench_gemm_cuda_info.txt`](bench_gemm_cuda_info.txt) | [`bench_gemm_cuda`](../../../benchmarks/bench_gemm_cuda.cpp) `--benchmark_filter=-Var/ --benchmark_repetitions=3 --benchmark_enable_random_interleaving=true`, build `CMAKE_CUDA_ARCHITECTURES=120a` | every level at its measured tile sizes (`CudaParams`, [`benchmarks/cuda_params.hpp`](../../../benchmarks/cuda_params.hpp)) and the cuBLAS references, GPU time of the GEMM alone, N = 256 … 16384; median of 3, coefficient of variation ≤ 2.4%; GPU, driver and load in the info file. The table in [docs/benchmarks.md](../../benchmarks.md#nvidia-rtx-5080--cuda) and the article's ladder |
| [`tile-sweeps/`](tile-sweeps/README.md) | `bench_gemm_cuda`, `bench_gemm_lowp_cuda` `*Var/` rows | the tile-size sweeps of every level ([docs/kernels/cuda.md](../../kernels/cuda.md)) |
| [`profile_level8_N8192.csv`](profile_level8_N8192.csv) | Nsight Compute | Level 8 (`kernel_tma`) at N = 8192: time, registers, occupancy limits, Tensor and FMA pipe activity, instructions, L2 hit rate, DRAM bytes |
| [`profile.csv`](profile.csv) | Nsight Compute 2026 (`ncu`) | per-level counters at N = 4096, f32 (tile sizes below) |

## Peaks

`cuda_peak`: each test is a kernel that does nothing else, timed with CUDA
events, best of 5. The FMA and MMA tests launch one full wave (84 SMs × 6
blocks of 256 threads); the copy is a grid-stride loop over 84 × 16 blocks. FMA and MMA tests run 16 independent chains per thread or warp on
registers, each started from a different value so the compiler cannot merge
them. The Tensor Core instruction count was checked with `ncu`
(`smsp__inst_executed_pipe_tensor.sum` = the expected 1,056,964,608).

| Test | Result | Clock under that load | Power |
|---|--:|--:|--:|
| FP32 FMA | 59.7 TFLOP/s | 2,827 MHz | 300 W |
| FP64 FMA | 0.82 TFLOP/s | 2,895 MHz | 102 W |
| FP16 `mma.sync`, fp32 accumulate | 124.4 TFLOP/s | 2,887 MHz | 114 W |
| DRAM copy, read + write | 812 GB/s | 2,895 MHz | 160 W |

FP32: 59.7 TFLOP/s at 2.83 GHz is about 251 flops per SM per cycle, 98% of
128 lanes × 2. FP16 Tensor Cores: 513 flops per SM per cycle. FP64: the
microbenchmark compiles to 128 DFMA and 640 NOP instructions per loop
body and reads 0.82 TFLOP/s with 4, 16 or 32 chains; the FP64 GEMM
kernels reach 0.96 TFLOP/s, so 0.82 understates the FP64 rate.

The clock is sampled by `nvidia-smi` while `cuda_peak hold` runs one test
for 8 s; `clock64()` inside the kernel is unusable for this, because the
compiler may move arithmetic across it.

## Profiles

```bash
ncu --clock-control none -k regex:'^kernel_<level>(<|$|\()' --launch-skip 1 --launch-count 1 \
    --csv --metrics <list> ./build/benchmarks/bench_gemm_cuda --benchmark_filter='^Cuda<Level>/f32/N=4096/'
```

One launch per level after the warm-up, at the GPU's normal clock
(`--clock-control none`; by default `ncu` locks it to the 2.70 GHz base
clock). The metrics:

| Metric | Meaning |
|---|---|
| `gpu__time_duration.sum` | kernel time, ns |
| `launch__registers_per_thread`, `launch__occupancy_limit_*` | registers, and blocks per SM allowed by registers / shared memory / warps |
| `sm__warps_active.avg.pct_of_peak_sustained_active` | achieved occupancy |
| `sm__pipe_fma_cycles_active…`, `sm__pipe_tensor_cycles_active…` | how busy the FMA and Tensor pipes are |
| `l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum` / `…_wavefronts_mem_shared_op_ld.sum` | shared-memory load bank conflicts / load wavefronts |
| `dram__bytes.sum`, `lts__t_sector_hit_rate.pct`, `l1tex__t_sector_hit_rate.pct` | DRAM traffic, L2 and L1 hit rates |

Summary at N = 4096 (full data in `profile.csv`). The profiles were taken
with Level 2 at BK 16, Level 4 at 8 × 8 per thread, Levels 5–6 at 4 × 4
warps (64 × 64 blocks) and Level 7 at 32 × 64 warp tiles; the measured
parameters differ for those levels ([docs/kernels/cuda.md](../../kernels/cuda.md)),
so the times and counters below describe those configurations, not the
rates in `bench_gemm_cuda.json`.

| Level | Time, ms | Regs | Occupancy | FMA pipe | Tensor pipe | Shared-load conflicts | DRAM, MB |
|---|--:|--:|--:|--:|--:|--:|--:|
| 0 naive | 36.9 | 32 | 99.7% | 13.4% | — | — | 2,286 |
| 1 shared tiles | 40.4 | 40 | 99.7% | 6.8% | — | 0.0% | 2,708 |
| 2 register tile | 5.81 | 128 | 32.9% | 50.1% | — | 47.0% | 554 |
| 3 double buffer | 5.16 | 128 | 32.4% | 56.0% | — | 47.2% | 777 |
| 4 vectorized | 5.01 | 128 | 32.9% | 54.2% | — | 40.0% | 553 |
| 5 WMMA | 9.55 | 40 | 97.5% | 3.2% | 11.9% | 87.5% | 1,261 |
| 6 mma.sync | 7.99 | 40 | 97.3% | 0.9% | 14.2% | 80.0% | 1,263 |
| 7 pipelined | 1.41 | 118 | 32.2% | 3.2% | 85.8% | 1.1% | 116 |
| 8 TMA, warp-specialised | 1.28 | 186 | 10.3% | 0.7% | 92.7% | 0.02% | 143 |

Level 8 at N = 4096 runs its 128 × 128 tile (4 consumer warps + 1
producer, 99,424 bytes of dynamic shared memory); at N = 8192 it runs the
128 × 256 tile, with the Tensor pipe 99.1% busy. Its warp instruction count
at N = 4096 is 75.6 M against Level 7's 221.7 M, for the same 33.6 M
`mma`.

The minimum DRAM traffic at N = 4096 is 201 MB in fp32 (A and B read, C
written) and 134 MB with fp16 inputs.

## Reproduce

```bash
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build --target cuda_peak bench_gemm_cuda
./build/benchmarks/cuda_peak > peak.csv
./build/benchmarks/bench_gemm_cuda --benchmark_filter=-Var/ --benchmark_repetitions=3 \
    --benchmark_enable_random_interleaving=true --benchmark_format=json > bench_gemm_cuda.json
```
