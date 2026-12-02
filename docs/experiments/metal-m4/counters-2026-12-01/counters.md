# Metal GPU counters

Means over each benchmark's own compute slices; percentages unless noted.

| Row | GEMM ms | Other GPU work | Aligned | Kernel Occupancy | Compute SIMD Groups Inflight | F32 Utilization | F32 Limiter | Instruction Throughput Limiter | L1 Register Residency | L1 Threadgroup Residency | Buffer L1 Miss Rate | L1 Cache Utilization | Last Level Cache Utilization | GPU Read Bandwidth |
|---|--:|--:|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| `MetalNaive:4096` | 1109 | 13% | yes | 98.7 | 94.8 | 7.7 | 14.5 | 63.0 | 0.2 | 0.0 | 11.1 | 11.5 | 84.8 | 17.9 |
| `MetalTiled:4096` | 874 | 0% | yes | 93.7 | 89.9 | 14.9 | 31.4 | 78.4 | 15.2 | 12.4 | 99.3 | 10.8 | 91.8 | 33.4 |
| `MetalRegTile:4096` | 998 | 0% | yes | 26.9 | 25.8 | 46.8 | 87.3 | 75.2 | 25.4 | 32.7 | 98.3 | 8.5 | 94.5 | 140.1 |
| `MetalSimd:4096` | 873 | 0% | yes | 26.3 | 25.2 | 80.5 | 96.6 | 93.9 | 6.5 | 0.0 | 40.4 | 10.4 | 97.4 | 226.2 |
| `MetalSimdTg:4096` | 863 | 5% | yes | 26.1 | 25.0 | 74.7 | 85.6 | 60.9 | 10.8 | 31.6 | 95.6 | 10.0 | 97.9 | 207.1 |
| `MetalSimdTgF16:4096` | 872 | 0% | yes | 26.4 | 25.3 | 84.5 | 92.4 | 73.2 | 4.3 | 18.1 | 69.4 | 7.6 | 94.5 | 106.7 |
| `MetalVariant/gemm_reg_tile_64x64_4x4:4096` | 1010 | 0% | yes | 31.2 | 30.0 | 41.8 | 70.4 | 68.3 | 29.0 | 27.4 | 99.2 | 7.6 | 94.1 | 206.6 |
| `MetalVariant/gemm_reg_tile_128x64_8x8:4096` | 1036 | 0% | yes | 21.1 | 20.2 | 40.0 | 69.1 | 52.7 | 33.5 | 35.6 | 97.3 | 8.4 | 93.2 | 105.2 |
| `MetalSimd:8192` | 1171 | 0% | yes | 26.9 | 25.9 | 42.0 | 50.2 | 82.0 | 9.3 | 0.0 | 52.1 | 5.8 | 98.3 | 396.1 |
| `MetalSimdTg:8192` | 973 | 0% | yes | 26.9 | 25.8 | 71.7 | 81.3 | 54.1 | 10.8 | 32.9 | 98.3 | 9.5 | 96.8 | 268.8 |
| `MetalMps:4096` | 876 | 0% | yes | 28.3 | 27.2 | 84.5 | 95.0 | 84.0 | 18.3 | 17.6 | 33.8 | 16.1 | 95.6 | 233.0 |
